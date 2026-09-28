# Safety Transport

Reference implementation and frozen summary outputs for **Safety Transport: Conservative Conformal Calibration under Distribution Shift**.

The repository implements Global APS, Mondrian APS, Safety Transport, and a label-free min/max optimal-transport (OT) reweighting baseline following Correia and Louizos (NeurIPS 2025). Safety Transport uses risk-stratified calibration, sparse-bin merging, and a transport-distance guard. The OT baseline is reported as an exploratory direct comparison on CIFAR-100-C and UCI-HAR; it uses only source labels and unlabeled target adaptation probabilities.

## Scope

The reported experiments cover CIFAR-10-C, CIFAR-100-C, ImageNet-to-ImageNet-R, and UCI Human Activity Recognition (UCI-HAR). Statistical inference is performed within each dataset; results must not be pooled across datasets into a single p value. UCI-HAR is the included non-image validation. See `results/external_validity_extension_matrix.md` for limits and planned extensions.

## Installation

```bash
python -m venv .venv
.venv\\Scripts\\activate  # Windows PowerShell
pip install -r requirements.txt
```

## Reproduction

No third-party data or pretrained model weights are redistributed. Obtain them directly from their official providers and set their local locations in the relevant configuration or command-line argument. The code intentionally does not download datasets.

The smallest end-to-end reproduction target is the UCI-HAR cross-subject protocol:

```bash
python src/run_021_uci_har_protocol.py \
  --config configs/021_uci_har_cross_subject.yaml \
  --data-root "D:/path/to/UCI HAR Dataset" \
  --output results/reproduced_uci_har.json
```

On PowerShell, replace `\\` with backticks or run the command on one line. The expected frozen output is `results/uci_har_cross_subject_summary.json`; it is supplied for comparison, not as a substitute for rerunning the protocol.

## Data and model access

Use only the applicable original-provider terms.

- UCI-HAR: UCI Machine Learning Repository, *Human Activity Recognition Using Smartphones*.
- CIFAR-10-C and CIFAR-100-C: the original benchmark release and its licence.
- ImageNet-1K validation and ImageNet-R: their official providers and access conditions.
- The ImageNet-R protocol uses torchvision ResNet-18 weights, subject to the PyTorch model-weights terms.

No raw observations, image assets, labels, pretrained checkpoints, or private credentials are included in this repository.

## Contents

- `src/` — implementation, runners, analysis scripts, and tests.
- `configs/` — frozen configurations used for the released protocols.
- `results/` — frozen summaries and run outputs needed to audit the reported results.
- `results/figure_source_data/` — CSV files underlying the manuscript figures.
- `DATA_AVAILABILITY.md` — data access, restrictions, and an exact statement of what is not redistributed.

## R21 and R22 reproduction materials

The selected R21 analysis code, protocols, hash manifests, and frozen aggregate records are in [`reproducibility/r21/`](reproducibility/r21/README.md). The R22 code-only reproduction bundle is in [`reproducibility/r22/`](reproducibility/r22/README.md). Both bundles exclude manuscript and supplement files, caches, and per-example arrays. The R22 records retain the ImageNet-D pooled result and material full-set fallback, as well as the historical CIFAR-10-C provenance discrepancy. Cache-based reruns require separately restored inputs; see the bundle READMEs and `DATA_AVAILABILITY.md` for scope and limitations.

## Citation

Please cite the accompanying manuscript and the `v1.0.0` software release. Repository citation metadata is in `CITATION.cff`.

## Licence

Code in this repository is released under the [MIT License](LICENSE). Third-party data, pretrained weights, and their metadata are excluded and remain subject to their original licences.
