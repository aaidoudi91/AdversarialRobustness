# Pre-registration: decoupling the aligned step and the noise (grid `decouple`)

Written on 2026-11-29, before any run of this grid was launched.

## Background

On the main grid (144 runs: alpha in {1.25, 1.5} eps, k in {0, ..., 2} eps, with and without projection),
the probability of collapsing within 60 epochs is described by a single quantity, found after looking at
the data. Per coordinate, in units of eps:
- m is the mean of the perturbation along sign(grad);
- s is the standard deviation of the perturbation.

The rule is P(collapse) = sigmoid(13.3 (m - s - 0.69)), and the 50 % boundary is at m - s = 0.69.
Without projection, m = alpha/eps and s = k/(sqrt(3) eps). On that grid, m and s were not varied
independently, and m only took the values 1.25 and 1.5 in the non-projected family.

## Design

Everything is as in the main experiment except alpha and k:
- N-FGSM (no projection), 60 epochs, constant learning rate 0.05, ResNet-18 w32, eps = 0.03;
- seeds 0, 1, 2;
- collapse = probe PGD-5 accuracy below half of its running maximum for at least one epoch.

There are new step sizes m in {0.75, 1.0, 1.75, 2.0}. For each m, s = m - z with
z in {0.39, 0.54, 0.69, 0.84, 0.99}, keeping s >= 0. For m = 0.75 this gives
z in {0.39, 0.54, 0.69}, plus s = 0 (z = 0.75). In total: 19 cells × 3 seeds = 57 runs.

Collapse detection has a blind spot: a run that collapses before its PGD accuracy ever reaches 15 % is
not flagged online. We count such a run as an immediate collapse (time 0) when two conditions hold:
- its probe PGD accuracy never exceeds 15 %;
- its last-epoch validation PGD-10 accuracy is below 10 %.

## Predictions (fixed now)

1. **Main prediction.** Within each m, the fraction of runs collapsed by epoch 60 increases with z. The
   50 % crossing lies between z = 0.54 and z = 0.84 for every m, whatever the step size.
2. **Quantitative prediction.**
   - Cells with z = 0.99 or 0.84: at least 2/3 runs collapse, for every m.
   - Cells with z = 0.39 or 0.54: at most 1/3 runs collapse, for every m.
   - Overall, the logistic rule fitted on the main grid (no refit) classifies at least 80 % of the
     57 runs correctly, with threshold 0.5 on P(collapse).
3. **What would refute the rule.** The boundary in z moves monotonically with m: for example, all
   m = 2 cells collapse while no m = 0.75 cell does. CO would then depend on m and s separately (for
   example on the ratio s/m, or on s alone), not on their difference.

## Analysis plan

We will:
- report the collapse fraction per cell, against z, one curve per m;
- give the accuracy of the frozen rule on the 57 runs;
- refit the logistic model on (m, s) on these runs alone, and compare its boundary with the frozen one.
