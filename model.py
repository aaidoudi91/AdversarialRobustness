#!/usr/bin/env python3
"""CIFAR-10 classifier with architecture stored in the checkpoint; inputs in [0, 1], log-probability outputs."""

import os

import torch
import torch.nn as nn
import torch.nn.functional as F

CIFAR_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR_STD = (0.2470, 0.2435, 0.2616)

ARCHS = {
    "lenet": {"name": "lenet"},
    "resnet18": {"name": "preact_resnet", "blocks": [2, 2, 2, 2], "width": 64, "normalize": True},
    "resnet18-w32": {"name": "preact_resnet", "blocks": [2, 2, 2, 2], "width": 32, "normalize": True},
    "resnet10-w32": {"name": "preact_resnet", "blocks": [1, 1, 1, 1], "width": 32, "normalize": True},
}


class LeNet(nn.Module):
    """Original starter network (logits); layer names match the legacy checkpoint."""

    def __init__(self):
        super().__init__()
        self.conv1 = nn.Conv2d(3, 6, 5)
        self.pool = nn.MaxPool2d(2, 2)
        self.conv2 = nn.Conv2d(6, 16, 5)
        self.fc1 = nn.Linear(16 * 5 * 5, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, 10)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))
        x = self.pool(F.relu(self.conv2(x)))
        x = torch.flatten(x, 1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x)


class PreActBlock(nn.Module):
    """Pre-activation basic residual block (BN-ReLU-conv twice)."""

    def __init__(self, in_planes, planes, stride):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_planes)
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.shortcut = None
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Conv2d(in_planes, planes, 1, stride, bias=False)

    def forward(self, x):
        out = F.relu(self.bn1(x))
        shortcut = self.shortcut(out) if self.shortcut is not None else x
        out = self.conv1(out)
        out = self.conv2(F.relu(self.bn2(out)))
        return out + shortcut


class PreActResNet(nn.Module):
    """PreAct ResNet for 32x32 inputs; width is the number of channels of the first stage."""

    def __init__(self, blocks=(2, 2, 2, 2), width=64, num_classes=10):
        super().__init__()
        self.conv1 = nn.Conv2d(3, width, 3, 1, 1, bias=False)
        layers, in_planes = [], width
        for i, n in enumerate(blocks):
            planes = width * 2 ** i
            for j in range(n):
                layers.append(PreActBlock(in_planes, planes, 2 if (i > 0 and j == 0) else 1))
                in_planes = planes
        self.layers = nn.Sequential(*layers)
        self.bn = nn.BatchNorm2d(in_planes)
        self.fc = nn.Linear(in_planes, num_classes)

    def forward(self, x):
        out = F.relu(self.bn(self.layers(self.conv1(x))))
        return self.fc(F.adaptive_avg_pool2d(out, 1).flatten(1))


def build_backbone(arch):
    """Create the logit-producing network described by an architecture dict."""
    if arch["name"] == "lenet":
        return LeNet()
    if arch["name"] == "preact_resnet":
        return PreActResNet(tuple(arch["blocks"]), arch["width"])
    raise ValueError("unknown architecture: {}".format(arch["name"]))


class Net(nn.Module):
    """Classifier used by the evaluator: backbone + optional input normalisation + log_softmax."""

    model_file = "models/default_model.pth"
    '''This file will be loaded to test your model.'''

    def __init__(self, arch=None):
        super().__init__()
        self.register_buffer("mean", torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(CIFAR_STD).view(1, 3, 1, 1), persistent=False)
        self._set_arch(dict(arch) if arch is not None else dict(ARCHS["lenet"]))

    def _set_arch(self, arch):
        self.arch = arch
        self.backbone = build_backbone(arch)

    def forward(self, x):
        if self.arch.get("normalize", False):
            x = (x - self.mean) / self.std
        return F.log_softmax(self.backbone(x), dim=1)

    def save(self, model_file):
        '''Save architecture and CPU weights.'''
        model_file = os.fspath(model_file)
        os.makedirs(os.path.dirname(os.path.abspath(model_file)), exist_ok=True)
        state = {k: v.detach().cpu() for k, v in self.state_dict().items()}
        torch.save({"arch": self.arch, "state_dict": state}, model_file)

    def load(self, model_file):
        '''Load a checkpoint; rebuild the network if its architecture differs. Legacy LeNet files are supported.'''
        ckpt = torch.load(model_file, map_location="cpu", weights_only=True)
        if isinstance(ckpt, dict) and "arch" in ckpt and "state_dict" in ckpt:
            arch, state = ckpt["arch"], ckpt["state_dict"]
        else:
            arch = dict(ARCHS["lenet"])
            state = {(k if k.startswith("backbone.") else "backbone." + k): v for k, v in ckpt.items()}
        if arch != self.arch:
            device, was_training = next(self.parameters()).device, self.training
            self._set_arch(dict(arch))
            self.to(device)
            self.train(was_training)
        self.load_state_dict(state)

    def load_for_testing(self, project_dir='./'):
        '''Called by the evaluator before testing; paths are relative to the project root. Do not change the prototype.'''
        self.load(os.path.join(project_dir, Net.model_file))


if __name__ == "__main__":
    import tempfile

    for name, arch in ARCHS.items():
        net = Net(arch).eval()
        x = torch.rand(4, 3, 32, 32, requires_grad=True)
        out = net(x)
        out.sum().backward()
        ok = tuple(out.shape) == (4, 10) and bool(out.isfinite().all()) and bool(x.grad.isfinite().all())
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, Net.model_file)
            net.save(path)
            fresh = Net()
            fresh.load_for_testing(tmp)
            fresh.eval()
            same = bool(torch.allclose(net(x), fresh(x), atol=1e-6))
            size = os.path.getsize(path) / 1e6
        n_params = sum(p.numel() for p in net.parameters())
        print("{:13s} params={:>9,d} ckpt={:6.1f}MB forward/grad ok={} roundtrip ok={}".format(
            name, n_params, size, ok, same))