# 2026-09-23 cross-dataset CIFAR-10-C validation

This dataset is held out from the CIFAR-100-C label-audit and score
comparisons. Before reading any CIFAR-10-C target outcomes, freeze the
seed-5 CIFAR-10 ResNet-18 checkpoint from the original project, its source
calibration split, and all 19 local CIFAR-10-C corruption families at
severities 1, 3, 5: 57 condition cells, each 10,000 images. The same base
images recur across corruptions; cells are dependent.

- Cache the source 5,000 calibration predictions and all target predictions
  with original 224x224 normalization, no retraining.
- First 2,500 target images per condition are adaptation; last 7,500 are
  evaluation. Four fused proxy risk bins with original sparse merging and
  Safety guard. Query 500 random adaptation labels allocated in proportion
  to unlabeled adaptation bin counts. Evaluate source Global, source
  Mondrian, original Safety, ordinary target-bin APS, 95% simultaneously
  certified target-bin APS, and certified target-global APS.
- Also evaluate randomized SAPS with fixed lambda=0.2 and the *same* 500
  selected target records. Use deterministic independent random numbers for
  calibration and evaluation candidate scores. The per-bin delta is
  `0.05/number_of_bins` for both APS and SAPS. No score parameter is tuned
  using CIFAR-10-C labels.
- Descriptive cross-dataset criterion: certified SAPS should reach worst-bin
  empirical coverage >=90% in at least 48/57 cells and mean set size below
  the original unlabeled Safety policy in at least 48/57 cells. The score
  method itself is published; this cannot establish new method novelty.
- Save fit thresholds before evaluation, per-example outcomes, hashes, and
  independently recomputed summaries. Report every condition and failure.
