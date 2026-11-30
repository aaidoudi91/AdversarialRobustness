# Why Does Random Initialization Prevent Catastrophic Overfitting?

Single-step adversarial training is fast, but its robustness to multi-step attacks can collapse within a fraction of an epoch. We varied the random-start radius and the projection onto the perturbation budget in FGSM-RS and N-FGSM, using CIFAR-10 and a width-32 PreAct ResNet-18. The study measures how the gradient-aligned step and the noise retained in the perturbation affect collapse.

> **Report:** The complete experimental protocol, baseline benchmarks, and statistical analyses are available in [`report/report.pdf`](report/report.pdf).

## Key results

- **Noise delayed collapse even as perturbations grew.** Without projection, at a step size of 1.5 ε, the median collapse time rose from 6.0 epochs at zero noise to 23.0 at a radius of 1.25 ε. At radii of 1.75–2 ε, none of 10 runs collapsed within 60 epochs.
- **A simple rule transferred to unseen step sizes.** The difference `m − s` between the gradient-aligned mean step and the noise standard deviation gave a 50% collapse boundary near 0.69 on the 144-run main grid. The frozen rule correctly classified 49 of 57 runs (86%) on a pre-registered grid. At the smallest step, `m = 0.75`, all runs remained stable through epoch 60.
- **The best main-grid cell scored 96.3.** N-FGSM with step and noise radius both equal to 1.25 ε reached 43.4% ℓ∞ and 52.9% ℓ₂ APGD-CE accuracy on held-out validation images.

| Main-grid setup, step and radius 1.25 ε | Clean | ℓ∞ APGD-CE | ℓ₂ APGD-CE | Score |
|---|---:|---:|---:|---:|
| N-FGSM, no projection | 68.6% | 43.4% | 52.9% | 96.3 |
| FGSM-RS, projected | 74.9% | 38.0% | 52.2% | 90.2 |

Means over three seeds. The score sums the two attacked accuracies. APGD-CE uses 100 iterations and budgets of 0.03 (ℓ∞) and 0.5 (ℓ₂). Checkpoints are selected by PGD-10 on 1,000 validation images and evaluated on 1,000 separate validation images.

![Collapse fraction by perturbation norm and by gradient-aligned step minus noise](report/figures/fig_mechanism.png)

[Full report](report/report.pdf) · [Main-grid results](results/co/co_configs.csv) · [Confirmation results](results/co/decouple_cells.csv) · [Pre-registration](report/prereg_decouple.md)

## Implementation

- `model.py` implements the CIFAR-10 classifier and the course checkpoint interface.
- `utils/data.py` builds the fixed 45,000/5,000 training/validation split and seeded batches.
- `utils/attacks.py` implements FGSM and PGD and wraps APGD-CE.
- `utils/co_train.py` runs one grid entry, logs PGD-5 probes and gradient alignment, and saves checkpoints.
- `utils/co_analyze.py` summarizes runs. `utils/co_figures.py` applies the sustained-collapse rule and generates the figures, tables, and statistical output.
- `utils/train.py`, `utils/sweep.py`, and `utils/evaluate.py` handle baseline training and checkpoint evaluation.

## Validation

Three CPU tests cover output shape and finite input gradients, checkpoint save/load from an explicit project directory, and accuracy aggregation including a short final batch. The tests use synthetic inputs. `test_project.py` is a separate clean-accuracy CLI for the course checkpoint interface.

## Reproduce

From the repository root, use a Python environment with a compatible PyTorch and torchvision build.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
```

**Train from scratch.** Use a fresh checkout for this step. Completed JSON logs cause the trainer to skip matching runs. Download CIFAR-10 before launching jobs.

```bash
python scripts/download_data.py --data-dir ./data
python -m utils.co_train --grid smoke --index 0 --device cpu --data-dir ./data

# Main grid: 90 runs at 1.5 ε and 54 runs at 1.25 ε
for i in $(seq 0 89); do
  python -m utils.co_train --grid full --index "$i" --device cuda --data-dir ./data
done
for i in $(seq 0 53); do
  python -m utils.co_train --grid full125 --index "$i" --device cuda --data-dir ./data
done

# Pre-registered grid: 57 runs
for i in $(seq 0 56); do
  python -m utils.co_train --grid decouple --index "$i" --device cuda --data-dir ./data
done
```

The main grid uses seeds 0–4 at step 1.5 ε and 0–2 at step 1.25 ε. The confirmation grid uses seeds 0–2. The split seed is 0 throughout. The main grid took about 50 GPU-hours on the Polytechnique teaching cluster. `scripts/co_pack_submit_x.sh` and `scripts/co_pack_x.sbatch` are the Slurm launchers.

## Limitations

The study uses one dataset, one architecture, and one ℓ∞ training budget. The main and confirmation grids use a constant learning rate, 3–5 seeds per setting, and a 60-epoch horizon. The collapse rule is based on PGD-5 probes over 256 images. The analytical step and noise statistics omit pixel clipping, and the fitted boundary has a small-step exception.

## Context

**Authors**: Antoine Delacour, Gaspard Malhomme, Aaron Aidoudi.

Project for the Data Science Lab course, M2 IASD, Université PSL. Supervised by Alexandre Vérine.


**References**: This work builds upon the following foundational papers in adversarial training and robustness evaluation:

- **Wong, E., Rice, L., & Kolter, J. Z. (2020).** *Fast is better than free: Revisiting adversarial training.* International Conference on Learning Representations (ICLR).
- **Andriushchenko, M., & Flammarion, N. (2020).** *Understanding and improving fast adversarial training.* Advances in Neural Information Processing Systems (NeurIPS).
- **de Jorge, P., Bibi, A., Volpi, R., Sanyal, A., Torr, P., Rogez, G., & Dokania, P. K. (2022).** *Make some noise: Reliable and efficient single-step adversarial training.* Advances in Neural Information Processing Systems (NeurIPS).
- **Croce, F., & Hein, M. (2020).** *Reliable evaluation of adversarial robustness with an ensemble of diverse parameter-free attacks.* International Conference on Machine Learning (ICML).