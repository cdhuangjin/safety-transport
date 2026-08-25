# IJAR submission statistics and figures

All reported inputs and derived values passed finite-value validation.

## Safety − Mondrian worst-bin coverage

| Dataset | Pairs | Mean difference | 95% cluster-bootstrap CI | Exact paired sign-test P |
|---|---:|---:|---:|---:|
| CIFAR-10-C | 475 | 13.32 pp | [11.22, 15.34] pp | 5.95e-117 |
| CIFAR-100-C | 18 | 20.24 pp | [16.94, 23.54] pp | 7.63e-06 |
| ImageNet-R | 5 | 11.25 pp | [11.25, 11.25] pp | 0.0625 |

Bootstrap intervals use 10,000 corruption-cluster resamples with NumPy RNG seed 20260824. Exact two-sided paired sign tests discard zero differences and use the binomial null.

## Validated ablation diagnostic

| Ablation (full − ablated) | Pairs | Worst-bin difference | Exact paired sign-test P |
|---|---:|---:|---:|
| transport_distance_guard | 18 | 13.44 pp | 0.000977 |
| sparse_bin_merging_1pct_adaptation | 18 | 6.35 pp | 0.000145 |

The diagnostic uses only frozen, validated CIFAR-100-C ablation records; its source filenames are listed in the JSON summary. Figure source CSVs are in `07_论文/ijar_submission/figure_source_data/`.
