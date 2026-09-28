# Data availability

This repository contains code, fixed configurations, frozen derived result summaries, and the three manuscript figure-source CSV files under `results/figure_source_data/`. It does not redistribute third-party datasets, raw observations, image files, labels, checkpoints, pretrained model weights, or ImageNet devkit materials.

The UCI-HAR cross-subject result can be reproduced using the original UCI Human Activity Recognition Using Smartphones data release. The visual benchmark protocols require separately obtained CIFAR-10-C, CIFAR-100-C, ImageNet-1K validation, and ImageNet-R resources from their original providers. Users are responsible for complying with all upstream access conditions and licences.

The source workspace may contain local data paths for execution, but those paths are not portable metadata and are deliberately not published here. This release does not download or mirror any dataset. The `v1.0.0` tag identifies the earlier public snapshot; the R22 code-only bundle is identified by the `r22-reproducibility` tag.

The `reproducibility/r21/` and `reproducibility/r22/` additions contain selected analysis code, protocols, hash manifests, and aggregate or split-level records. They exclude probability caches, ordered image paths, per-example predictions and traces, frozen per-split fits, and all manuscript and supplement files. The R22 ImageNet-D records retain the pooled result and full-set behavior; the CIFAR-10-C historical aggregate remains identified as a provenance audit. A fresh cache-based rerun requires the separately held inputs. The original ImageNet-D cache-inference environment and CPU/RAM details are not retained, so the repository alone does not provide a complete end-to-end reproduction from pixels.
