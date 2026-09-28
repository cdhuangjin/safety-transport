# Prespecified sensitivity and shift-aware baseline protocol (r19)

## Objective and scope

This analysis checks whether the guarded policy's empirical behavior depends on one parameter setting. It reuses archived probability/label caches; it does not train or tune the image classifiers. All parameter values below are evaluated and reported. No setting is selected by target evaluation labels. The eight-family CIFAR-100-C screen was previously used in method development, and the nine-family holdout has already been reported in the earlier version; these are retrospective robustness analyses, not new untouched test sets.

## Fixed method semantics

- APS candidate scores are cumulative normalized probability through the candidate label, with stable descending-probability order and class-index tie breaking. A prediction set is exactly `{k: S_k(x) <= q}` for every method.
- The combined proxy is `0.625 * (1 - max_k p_k) + 0.375 * H(p)/log(K)`. Confidence-only is `1-max(p)`; entropy-only is `H(p)/log(K)`.
- The reference configuration is guard `0.125`, four quantile bins, minimum adaptation-bin count 50, 25% adaptation, combined proxy, and 1-D Wasserstein distance. Guard 0.125 preserves the scale behavior of the archived implementation, which used the algebraically equivalent unnormalized proxy `0.5 confidence + 0.3 entropy` with guard 0.10.
- Bins are formed from the source-calibration and target-adaptation proxies before evaluation. Sparse adjacent target bins are merged using the archived deterministic rule until the minimum count is met or one bin remains. The evaluation bin IDs are frozen within a fit and shared by Global APS and Safety Transport.
- Within each retained bin, source APS scores are reweighted by 10-bin target/source proxy histogram ratios with add-one smoothing. The local threshold is the weighted 90th percentile, lower bounded by the source Global APS threshold. If the global or any within-bin distance exceeds its guard, a bin uses threshold one when its local distance is at least 75% of the guard or its adaptation count is at most 10% of the adaptation split; other bins use the source global threshold. Threshold one explicitly returns the full output support. No target labels enter fitting.

## One-factor-at-a-time grid

The reference row is evaluated once. Each remaining row changes exactly one field while all other fields stay at reference values.

| Factor | Prespecified values |
|---|---|
| Guard | 0.05, 0.10, 0.125, 0.15, 0.20 |
| Retained risk bins before sparse merging | 2, 4, 6, 8 |
| Minimum target adaptation count per bin | 25, 50, 100 |
| Adaptation fraction | 10%, 25%, 50% |
| Risk proxy | confidence, normalized entropy, combined |
| Guard distance statistic | 1-D Wasserstein, two-sample Kolmogorov--Smirnov statistic |

The grid has 15 unique configurations including the scale-equivalent reference. The KS run uses threshold 0.125 as a declared numerical sensitivity value; its scale is not directly comparable with a Wasserstein distance. The same histogram ratio estimator is retained so that this row changes only the guard statistic.

## Datasets and fixed evaluation samples

1. CIFAR-100-C family screen: eight previously screened corruption families, severities 1/3/5, 24 cells. For adaptation-fraction comparisons, positions 0--4,999 form the unlabeled adaptation reservoir; positions 5,000--9,999 are the shared 5,000-example evaluation set. The selected adaptation sizes are 1,000, 2,500, and 5,000.
2. CIFAR-100-C family holdout: nine pre-existing held-out families, the same severity levels and 27 cells. The same fixed position rule gives the same adaptation and evaluation sizes as the family screen.
3. Natural shift: ImageNet-R probabilities from the archived TorchVision ConvNeXt-Tiny cache, 30,000 target examples and 50,000 ImageNet-1K validation examples. Five fixed split seeds (5, 17, 29, 41, 53) are reused. For each seed, a seeded permutation reserves the last half as a fixed 15,000-example evaluation set and the first half as an adaptation reservoir; selected adaptation sizes are 3,000, 7,500, and 15,000. The five splits reuse the same images and are reported as split sensitivity, not independent datasets.

The CIFAR corruption cells share underlying clean images. The screen has eight family clusters and the holdout has nine; uncertainty intervals resample corruption families, average severity cells within family, and use 50,000 percentile-bootstrap replicates with seed 20260926. Report family-equal effects and intervals; do not treat individual severity cells as independent. ImageNet-R summaries report every prespecified split and the median/range without inferential p-values.

## Stronger shift-aware comparator

On the nine-family CIFAR-100-C holdout only, compare source Global APS, Safety Transport, and estimated density-ratio weighted APS (WCP). Use the 25% adaptation split (first 2,500 target rows) and fixed final 5,000 target rows for evaluation. Split the 5,000 source rows into 2,500 unlabeled rows for domain-ratio estimation and 2,500 labeled rows for APS calibration; Global APS and Safety Transport use this same 2,500-label calibration portion for the matched comparison.

Estimate `p(target | p(x))` with a fixed `StandardScaler + LogisticRegression(C=1, max_iter=1000)` domain classifier on log-clipped probability vectors, using source/target domain labels only. Convert posterior odds to source-to-target density ratios with the sample-count correction; clip only posterior probabilities to `[1e-6, 1-1e-6]` for finite arithmetic. WCP uses the exact weighted-quantile construction with the test-point weight placed at infinity; no target class label is used. Report weight effective sample size and ratio summaries. This comparator assumes covariate shift and an accurate likelihood-ratio estimate. Because the ratio is estimated in compressed probability-vector space, the experiment is diagnostic and does not inherit the known-ratio finite-sample guarantee.

The baseline follows Tibshirani et al., *Conformal Prediction Under Covariate Shift* (NeurIPS 2019; DOI 10.48550/arXiv.1904.06019). It is a principled shift-aware conformal comparator, not a claim that every shift is covariate shift.

## Endpoints and record retention

For every dataset/configuration/cell, save fitted thresholds, bin edges, bin counts, guard distances, fallback flag, evaluation bin IDs, per-example hit and set-size vectors, and input/code hashes. Primary descriptive endpoints are worst-bin coverage and mean set size; also report marginal coverage, number of retained bins, q=1 bin count, fallback count, and full-set rate. Report no single extreme p-value. Do not pool datasets.

## Claims boundary

These are finite benchmark analyses with reused model outputs and known data dependence. They do not establish universal superiority or conditional coverage under arbitrary shift. The exact historical 475-cell CIFAR-10-C result remains separately unresolved until its original five-seed predictions and traces are available or regenerated.
