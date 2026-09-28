# R22 reproducibility release

This directory contains code, frozen protocols, aggregate and split-level records, verifier summaries, and figure-source tables for the R22 analysis. It contains no manuscript or supplement source, PDFs, rendered figures, probability caches, image paths, frozen per-split fits, raw observations, or per-example outcome arrays.

`MANIFEST.sha256` lists checksums for the files in this directory other than the manifest itself. The adjacent `.gitignore` blocks common probability-cache and per-example output formats from accidental addition.

The frozen records retain the reported limitations and negative outcomes. In particular, the ImageNet-D pooled median worst-bin coverage is 0.183 for both Safety Transport and Global APS and 0.309 for Mondrian APS; the Safety Transport set-size cost and the material full-set fallback are retained in the aggregate/split records. The historical CIFAR-10-C discrepancy remains identified as a provenance audit, separate from corrected analyses.

## Included analyses

- `p0_cifar10c_audit/`: historical 475-cell CIFAR-10-C aggregate audit and its distinct 57-cell invariant summary.
- `p1_sensitivity/`: the prespecified 15-configuration CIFAR-100-C/ImageNet-R sensitivity runners, aggregate records, and estimated-ratio weighted APS records. Per-example traces are excluded.
- `cifar100c_heldout_family_analysis/`: held-out corruption-family aggregation, protocol, aggregate inputs, and verifier outputs. Probability caches are excluded.
- `imagenet_d/20260925_primary_aps_external/`: primary APS runner, protocol, aggregate/split-level records, and independent verification summary. ImageNet-D probability caches, ordered image paths, and frozen fits are excluded.
- `implementation/`: compact APS-score and risk-proxy helpers with invariant checks. This subset is provided for direct inspection of set semantics; it is not a standalone implementation of the full R22 policy. The frozen sensitivity and ImageNet-D runners above are the analysis-specific executable references.
- `figure_source_data/`: aggregate CSV source tables only.

## Available checks

From the repository root, the historical CIFAR-10-C aggregate audit can be recomputed with:

```powershell
python reproducibility/r22/p0_cifar10c_audit/audit_cifar10c_p0.py --output reproducibility/r22/p0_cifar10c_audit/recomputed_audit.json
```

The CIFAR-100-C held-out-family aggregate can be regenerated from its included condition-level records with:

```powershell
python reproducibility/r22/cifar100c_heldout_family_analysis/analyze_holdout.py
```

The full sensitivity and ImageNet-D runners need the separately held probability caches and mapping inputs. The sensitivity runners expect the archived material root in `PAPERSPINE_MATERIALS`; the ImageNet-D runner documents its relative cache locations in its protocol. Restoring provider data and exact cache files is required for numerical reruns.

## Reproduction boundary

The archived source/target probability caches, ImageNet-D image-path mapping inputs, and per-example traces are not redistributed. A cache-based numerical rerun requires locally restoring the exact inputs identified by the accompanying hash manifests. Recomputing image probabilities also requires provider-held images and model weights. The original ImageNet-D cache-inference environment and its CPU/RAM details are unavailable in the retained records. Thus this repository supports inspection of code/protocols and audit of frozen aggregate records; a clean checkout alone does not reproduce every result from pixels.

No third-party images, labels, checkpoints, or pretrained weights are included. Their providers' access and license terms continue to apply. The MIT license applies to the authors' code only.
