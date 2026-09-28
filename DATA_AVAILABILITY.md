# Data availability

This repository contains code, fixed configurations, frozen derived result summaries, and the three manuscript figure-source CSV files under `results/figure_source_data/`. It does not redistribute third-party datasets, raw observations, image files, labels, checkpoints, pretrained model weights, or ImageNet devkit materials.

The UCI-HAR cross-subject result can be reproduced using the original UCI Human Activity Recognition Using Smartphones data release. The visual benchmark protocols require separately obtained CIFAR-10-C, CIFAR-100-C, ImageNet-1K validation, and ImageNet-R resources from their original providers. Users are responsible for complying with all upstream access conditions and licences.

The source workspace may contain local data paths for execution, but those paths are not portable metadata and are deliberately not published here. This release does not download or mirror any dataset. The `v1.0.0` tag identifies the exact public code and derived artifacts cited by the manuscript.

The `reproducibility/r21/` addition contains analysis code, protocols, and aggregate result records. It excludes probability caches, image-path manifests, per-example predictions and traces, frozen per-split fits, and all manuscript and supplement files. The ImageNet-D aggregate retains the reported negative outcomes and full-set behavior. A fresh cache-based rerun requires the separately held inputs; the original cache-inference environment is not fully captured, so the repository does not provide a complete end-to-end reproduction from a clean checkout alone.
