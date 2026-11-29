"""White-box attacks: FGSM, PGD (Linf/L2, EOT, restarts) and a torchattacks APGD-CE wrapper.
Smoke test on the starter model: python -m utils.attacks"""

from __future__ import annotations

import contextlib
import time

import torch
import torch.nn.functional as F

from .common import DEFAULT_DATA_DIR, REPO_ROOT, get_device, set_seed

NORMS = ("linf", "l2")


def _flat_norm(t: torch.Tensor) -> torch.Tensor:
    """Per-sample L2 norm, shaped (B, 1, 1, 1) for broadcasting."""
    return t.flatten(1).norm(p=2, dim=1).view(-1, 1, 1, 1)


def _grad(model, x_adv: torch.Tensor, y: torch.Tensor, eot_iter: int = 1) -> torch.Tensor:
    """Input gradient of the summed CE loss, averaged over eot_iter forward passes (EOT)."""
    x_adv = x_adv.detach().requires_grad_(True)
    total = torch.zeros_like(x_adv)
    with torch.enable_grad():
        for _ in range(eot_iter):
            loss = F.cross_entropy(model(x_adv), y, reduction="sum")
            (g,) = torch.autograd.grad(loss, x_adv)
            total += g
    return total / eot_iter


def project(x_adv: torch.Tensor, x: torch.Tensor, eps: float, norm: str) -> torch.Tensor:
    """Project onto the eps-ball around x for the given norm, then onto the [0, 1] box."""
    delta = x_adv - x
    if norm == "linf":
        delta = delta.clamp(-eps, eps)
    else:
        delta = delta * torch.clamp(eps / _flat_norm(delta).clamp_min(1e-12), max=1.0)
    return (x + delta).clamp(0.0, 1.0)


def _random_start(x: torch.Tensor, eps: float, norm: str) -> torch.Tensor:
    """Random point inside the eps-ball (uniform box for Linf, uniform ball for L2)."""
    if norm == "linf":
        delta = (torch.rand_like(x) * 2 - 1) * eps
    else:
        d = torch.randn_like(x)
        d = d / _flat_norm(d).clamp_min(1e-12)
        r = torch.rand(x.shape[0], 1, 1, 1, device=x.device) ** (1.0 / x[0].numel())
        delta = d * r * eps
    return (x + delta).clamp(0.0, 1.0)


def fgsm(model, x, y, eps: float, random_start: bool = False, alpha: float | None = None,
         k: float | None = None, clip: bool = True):
    """Linf one-step attack; with random_start it is FGSM-RS (alpha defaults to 1.25 * eps).

    k is the radius of the uniform random start (default eps). clip=False skips the projection onto
    the eps-ball (N-FGSM, de Jorge et al. 2022): the perturbation can reach k + alpha, and only the
    [0, 1] box is enforced. The defaults reproduce the original FGSM-RS exactly."""
    if random_start:
        alpha = 1.25 * eps if alpha is None else alpha
        x0 = _random_start(x, eps if k is None else k, "linf")
        x_adv = x0 + alpha * _grad(model, x0, y).sign()
        out = project(x_adv, x, eps, "linf") if clip else x_adv.clamp(0.0, 1.0)
        return out.detach()
    alpha = eps if alpha is None else alpha
    x_adv = x + alpha * _grad(model, x, y).sign()
    return (project(x_adv, x, eps, "linf") if clip else x_adv.clamp(0.0, 1.0)).detach()


def pgd(model, x, y, eps: float, norm: str = "linf", steps: int = 10, alpha: float | None = None,
        random_start: bool = True, restarts: int = 1, eot_iter: int = 1):
    """PGD with signed (Linf) or normalised (L2) steps; keeps, per sample, the restart with highest loss."""
    if norm not in NORMS:
        raise ValueError(f"norm must be one of {NORMS}")
    alpha = 2.5 * eps / steps if alpha is None else alpha
    best_x = x.clone()
    best_loss = torch.full((x.shape[0],), float("-inf"), device=x.device)
    for _ in range(restarts):
        x_adv = _random_start(x, eps, norm) if random_start else x.clone()
        for _ in range(steps):
            g = _grad(model, x_adv, y, eot_iter)
            step = alpha * g.sign() if norm == "linf" else alpha * g / _flat_norm(g).clamp_min(1e-12)
            x_adv = project(x_adv + step, x, eps, norm)
        with torch.no_grad():
            out = model(x_adv)
            loss = F.cross_entropy(out, y, reduction="none") + 1e6 * (out.argmax(1) != y).float()
        better = loss > best_loss
        best_x[better] = x_adv[better]
        best_loss = torch.where(better, loss, best_loss)
    return best_x.detach()


@contextlib.contextmanager
def preserve_rng():
    """Restore global RNG states on exit (torchattacks reseeds the global generator)."""
    cpu = torch.get_rng_state()
    cuda = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    mps = None
    try:
        mps = torch.mps.get_rng_state() if torch.backends.mps.is_available() else None
    except (AttributeError, RuntimeError):
        pass
    try:
        yield
    finally:
        torch.set_rng_state(cpu)
        if cuda is not None:
            torch.cuda.set_rng_state_all(cuda)
        if mps is not None:
            torch.mps.set_rng_state(mps)


def apgd_ce(model, x, y, eps: float, norm: str = "linf", steps: int = 100, restarts: int = 1,
            eot_iter: int = 5, seed: int = 0):
    """APGD-CE through torchattacks, with the platform's defaults (100 steps, 1 restart, EOT 5)."""
    import torchattacks
    atk = torchattacks.APGD(model, norm="Linf" if norm == "linf" else "L2", eps=eps, steps=steps,
                            n_restarts=restarts, seed=seed, loss="ce", eot_iter=eot_iter)
    with preserve_rng():
        return atk(x, y).detach()


def attack_library_info() -> dict:
    """Version of torchattacks, to be stored with every result."""
    try:
        import torchattacks
        return {"torchattacks": torchattacks.__version__}
    except ImportError:
        return {"torchattacks": None}


def run_attack(name: str, model, x, y, eps: float, norm: str = "linf", **kwargs):
    """Dispatch by name: 'fgsm', 'pgd' or 'apgd-ce'."""
    if name == "fgsm":
        if norm != "linf":
            raise ValueError("fgsm is implemented for Linf only")
        return fgsm(model, x, y, eps, **kwargs)
    if name == "pgd":
        return pgd(model, x, y, eps, norm=norm, **kwargs)
    if name == "apgd-ce":
        return apgd_ce(model, x, y, eps, norm=norm, **kwargs)
    raise ValueError(f"unknown attack '{name}'")


def perturbation_violation(x, x_adv, eps: float, norm: str) -> float:
    """Largest excess of the perturbation over eps or of pixels outside [0, 1]; <= ~1e-5 means valid."""
    delta = x_adv - x
    size = delta.abs().flatten(1).amax(1) if norm == "linf" else delta.flatten(1).norm(dim=1)
    range_excess = torch.maximum((-x_adv).amax(), (x_adv - 1).amax())
    return float(torch.maximum((size - eps).amax(), range_excess))


if __name__ == "__main__":
    import model as starter
    from .data import load_cifar10, make_split

    dev = get_device()
    set_seed(0)
    images, labels = load_cifar10(DEFAULT_DATA_DIR, train=True)
    _, val_idx = make_split(len(labels), 5000, 0)
    idx = val_idx[:500]
    x = images[idx].float().div(255).to(dev)
    y = labels[idx].to(dev)

    net = starter.Net().to(dev)
    net.load_for_testing(REPO_ROOT)
    net.eval()

    def acc(inp: torch.Tensor) -> float:
        with torch.no_grad():
            return 100 * (net(inp).argmax(1) == y).float().mean().item()

    print("device:", dev, "|", attack_library_info())
    print(f"natural accuracy (500 val images): {acc(x):.1f}")
    configs = [("linf", 0.03), ("l2", 0.5)]
    for norm, eps in configs:
        runs = [("pgd", {"steps": 10}), ("pgd", {"steps": 50, "restarts": 2}), ("apgd-ce", {})]
        if norm == "linf":
            runs.insert(0, ("fgsm", {}))
        for name, kw in runs:
            t0 = time.time()
            try:
                adv = run_attack(name, net, x, y, eps, norm, **kw)
            except ImportError:
                print(f"{norm} {name:8s} skipped: run 'python -m pip install torchattacks'")
                continue
            viol = perturbation_violation(x, adv, eps, norm)
            print(f"{norm:4s} eps={eps:<5} {name:8s} {str(kw):32s} acc={acc(adv):5.1f}  "
                  f"violation={viol:+.1e}  time={time.time() - t0:.1f}s")

    import torchattacks
    set_seed(123)
    expected = torch.rand(1)
    set_seed(123)
    torchattacks.APGD(net, norm="Linf", eps=0.03, steps=2)(x[:8], y[:8])
    print("raw torchattacks preserves RNG:", bool(torch.equal(expected, torch.rand(1))))
    set_seed(123)
    apgd_ce(net, x[:8], y[:8], 0.03, "linf", steps=2)
    print("apgd_ce wrapper preserves RNG:", bool(torch.equal(expected, torch.rand(1))))

