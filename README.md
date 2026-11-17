# DataLab A3 — Training robust neural networks

CIFAR-10 starter for the IASD DataLab course. The starter retains the original
small convolutional network and checkpoint interface. The objective is to study
and improve robustness through well-controlled experiments.

## Submission contract

Keep `model.py` at the repository root and expose a `torch.nn.Module` subclass
called `Net`, constructible with no arguments. Keep this method signature:

```python
def load_for_testing(self, project_dir='./'):
    ...
```

The evaluator constructs `Net()`, moves it to the evaluation device, then calls
`load_for_testing(project_dir=...)`. All checkpoint paths must be relative to
that directory. The default checkpoint is `models/default_model.pth`; commit the
selected checkpoint, not the dataset. A custom training checkpoint is not selected
automatically by the evaluator.

`forward` receives floating-point images with shape `(N, 3, 32, 32)` and pixel
values in `[0, 1]`, produced by `ToTensor()` without external normalisation.
Return finite class scores with shape `(N, 10)`. The baseline returns
log-probabilities. Keep the input differentiable so gradient-based attacks can be
computed; apply any required normalisation inside your model. Do not rely on
absolute paths, network access or the caller's current working directory.

## Local environment and baseline

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python scripts/download_data.py --data-dir ./data
python model.py --device cpu --data-dir ./data
# Force a new training run (this replaces the selected checkpoint):
python model.py --force-train --num-epochs 10 --data-dir ./data
python test_project.py . --data-dir ./data --num-samples 5
```

`--download` is also accepted by `model.py` and `test_project.py` when downloads
are appropriate. Compute jobs should use data downloaded in advance. The baseline
uses the first 1,024 examples of the **training split** for local validation;
the platform uses the separate CIFAR-10 test split. Do not tune on test labels.
Local and platform values need not match.

The local test measures natural accuracy only; it does **not** demonstrate
adversarial robustness. Randomised models can use `--num-samples` to average
correct predictions over repeated forward calls. This is not a majority vote.

Test from another directory using absolute paths:

```bash
project_dir="$PWD"
cd /tmp
"$project_dir/.venv/bin/python" "$project_dir/test_project.py" "$project_dir" \
  --data-dir "$project_dir/data" --device cpu
```

The local natural-accuracy calculation now accumulates every batch, including a
short final batch. Older versions returned only the final batch's accuracy.
`net.eval()` is used for evaluation. Old displayed scores should not be treated
as a numerical reference for this corrected calculation.

## MesoNET / Juliet

Your account profile must be complete and the teacher must have added you to the
IASD project. Use your assigned project account; no teacher account is embedded
in these scripts. Juliet was checked on 11 November 2026: Python 3.9.25 and the
`mesonet` partition are available. No module command was present in that session.

A separate requirements file reproduces the already tested teaching-demo stack:
Torch 2.0.1+cu117, torchvision 0.15.2+cu117, NumPy 1.26.4. These pins are **only**
for that Python 3.9 / CUDA 11.7 environment. Generic `requirements.txt` remains
unpinned for other supported Python environments; do not use the Juliet pins on
Python 3.13. Use an appropriate official PyTorch build if the cluster changes.

```bash
# On Juliet, after copying/cloning your project:
bash scripts/setup_env.sh
export DATALAB_DATA="$PWD/data"  # or a persistent data directory you can access
.venv/bin/python scripts/download_data.py --data-dir "$DATALAB_DATA"
export DATALAB_ACCOUNT=YOUR_ASSIGNED_PROJECT_ACCOUNT
bash scripts/submit.sh --num-epochs 10 --batch-size 64
squeue -u "$USER"
tail -f logs/datalab-a3-JOBID.out
```

The example requests one GPU, four CPU cores, 8 GiB RAM and 30 minutes. Adjust the
request to your measured workload and allocation; it is not a runtime guarantee.
The wrapper creates `logs/` **before** submitting. `DATALAB_VENV` and
`DATALAB_PYTHON` may select a different environment/interpreter. For a generic
installation: `bash scripts/setup_env.sh requirements.txt`.

Optional rsync workflow, from your local project:

```bash
export DATALAB_REMOTE=juliet:/home/YOUR_ID/datalab-a3
bash scripts/push.sh
# Later, retrieve logs without checkpoints or datasets:
bash scripts/pull.sh
```

Push excludes data, logs, environments and checkpoints. The initial checkpoint is
therefore not copied by push; the training job creates it. Retrieve the selected
checkpoint explicitly before committing it for evaluation. No `--delete` is used.

## Experiments and submission checks

Study one or two ideas thoroughly. Keep seeds, configuration, validation split,
training cost and checkpoint selection explicit. Compare attack budgets and
computation fairly, perform ablations, interpret trends and report limitations.
A weak attack is not proof of robustness. Randomised defences need attacks that
account for the randomness (EOT).

Before submission, test a fresh clone, verify `load_for_testing` loads the intended
checkpoint, and run `python -m unittest discover -s tests -v`. The controlled tests
need only CPU and do not download CIFAR-10 or train a network.

Course deadlines and oral/report requirements are announced on the course site.
This README does not invent an A3 Classroom link or change the presentation format.

## Starter provenance

Adapted from the original private Master-IASD A3 starter:
`Master-IASD/data-science-lab-autumn-2025-assignment3-2025-prds_assignment3_base_repos`
at commit `a4d66cc763897ad462e8fb6cbba27514e3012411`. The original repository and its history are preserved.
This clean starter contains the original lightweight baseline checkpoint and the
2026 MesoNET and validation updates, without copying the former LFS history.
