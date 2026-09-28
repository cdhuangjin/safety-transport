# R21 reproduction materials

This directory contains selected code, protocols, and frozen aggregate records for the R21 analyses. It does not contain manuscript or supplement files, figures, probability caches, image paths, per-example predictions, split indices, or per-example trace arrays.

The included outputs are retained as reported, including ImageNet-D negative outcomes and full-set behavior. Reproducing the cache-based analyses requires locally restoring the inputs described below. The repository alone is not sufficient for a fresh end-to-end rerun; the original inference environment for the private probability caches is not fully captured.

## CIFAR-10-C audit

`cifar10c_audit/` contains the aggregate audit script, its aggregate input tables, protocol, and the frozen audit output. Recompute the audit from the repository root with:

```powershell
python reproducibility/r21/cifar10c_audit/audit_cifar10c_p0.py --output reproducibility/r21/cifar10c_audit/p0_audit_results.json
```

The historical 475-cell aggregate does not include the original per-example traces or frozen evaluation-bin assignments. The audit output records that limitation.

## Sensitivity analyses

`cifar_sensitivity/` contains the frozen sensitivity and weighted APS baseline runners, summarization and validation utilities, protocol, aggregate records, and hash manifests. Install dependencies from the repository's `requirements.txt`, then set `PAPERSPINE_MATERIALS` to a local directory containing the archived inputs expected by the scripts:

- `20260923_cifar100c_family_screen/cache/`
- `20260923_cifar100c_heldout_families/cache/`
- `20260923_backbone_robustness/cache_convnext_full/`

Then run from the repository root:

```powershell
$env:PAPERSPINE_MATERIALS = 'D:\path\to\materials'
python reproducibility/r21/cifar_sensitivity/run_sensitivity.py
python reproducibility/r21/cifar_sensitivity/run_wcp_baseline.py
```

These runners generate local trace arrays. The arrays and source caches remain excluded from this repository. The included hash manifests identify the archived inputs and generated traces used for the frozen aggregates; they do not make those files publicly available.

## ImageNet-D primary APS assessment

`imagenet_d/20260925_primary_aps_external/` contains the frozen primary-policy runner and independent verifier. The archived aggregate and verification summary are included under `output/`. To rerun, restore the exact inputs locally under `reproducibility/r21/imagenet_d/` at the paths expected by the scripts:

- `20260923_large_backbone_prior_transport/cache_full/imagenet_val_probabilities.npz`
- `20260924_imagenet_d_external_gate/output/imagenet_d_probabilities.npz`
- `20260924_imagenet_d_external_gate/output/ordered_paths.json`
- `20260924_imagenet_d_external_gate/external_sources/imgnet_d2imgnet_id.txt`

The target cache contains mapped labels used after policy fitting for evaluation. The path list and mapping are also inputs to the recorded integrity manifest. None of these inputs is included here. The runner creates frozen-fit files, split records, per-example outputs, and manifests locally; those outputs are not redistributed. Run the verifier after a complete fresh run to check the restored inputs and generated artifacts.

## Reproduction boundary

These materials support inspection of the code and protocols and recomputation of the included aggregate audit. Cache-based numerical reruns require the non-redistributed inputs, and exact cache provenance does not recreate the original model-inference environment. See the repository's `DATA_AVAILABILITY.md` for the release boundary.
