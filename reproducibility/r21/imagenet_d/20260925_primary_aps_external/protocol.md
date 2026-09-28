# Frozen primary-method ImageNet-D external assessment — 2026-09-25

## Question

Does the manuscript's APS/Wasserstein Safety Transport policy show the same empirical worst-risk-bin coverage/efficiency pattern on the complete ImageNet-D benchmark when it is evaluated in the full 1,000-class ImageNet output space? The previous ImageNet-D audit evaluated a related LAC/class-mean rule and is not used as evidence for this question.

## Frozen inputs and mapping

- Target probabilities and labels: all 4,835 images in the pinned public ImageNet-D snapshot, using the pinned Hugging Face snapshot and official GitHub class-to-ImageNet-1K mapping already recorded in the 2026-09-24 ImageNet-D audit.
- Model: `convnext_large_mlp.clip_laion2b_augreg_ft_in1k`; use the existing frozen 1,000-output probabilities and exact source ImageNet validation probabilities. No new inference, training, or model selection.
- Each target image has 1–3 official acceptable ImageNet-1K labels. Target APS nonconformity is the minimum cumulative probability through any official acceptable label. Coverage means the prediction set contains at least one acceptable output. The target labels are never used in adaptation, proxy binning, transport fit, or threshold selection.
- Source calibration uses the same single-label ImageNet-1K validation labels as the frozen source cache.

## Frozen method and comparisons

- Implement the unchanged policy in `20260923_backbone_robustness/evaluate_backbones.py::transport_fit`, and its helpers `fused_proxy`, `bin_ids`, and `split_indices` in `20260923_target_audit_gate/target_audit_gate.py`.
- Use a 25% unlabeled adaptation partition within each cohort. Risk-bin edges use the exact order-statistic quartile convention in the frozen source implementation, on pooled source plus adaptation proxy values; adjacent sparse adaptation bins are merged until every retained bin has at least 50 adaptation records. A threshold of one explicitly selects all 1,000 labels, even when float32 cache rows sum slightly above one.
- Keep the original 90% source APS quantile, 0.10 Wasserstein distance guard, conservative local threshold maximum, and the frozen global/maximal fallback rule. No parameter tuning.
- Compare source Global APS, source class-Mondrian APS, and Safety Transport on the same evaluation examples. All methods preserve the complete 1,000-class output space.
- Cohorts are pooled, background, texture, and material. Use the fixed seeds 20261001 through 20261100 for 100 randomized 25/75 adaptation/evaluation splits per cohort. Save all split indices and per-example predictions.

## Endpoints and interpretation

For each split and method, report marginal coverage, empirical coverage in each fixed risk bin, worst-bin coverage, mean set size, and full/empty-set rates. Also report source top-1 accuracy and target top-1-within-acceptable-labels. Summarize the distribution across randomized splits with 5th/50th/95th percentiles. These 100 splits reuse the same finite benchmark; their spread is split sensitivity, not 100 independent replications and not a confidence interval over datasets or future samples. Report all outcomes without a success gate or post-hoc tuning.

## Exclusion restrictions and integrity

The target labels are used only after thresholds, bins, and policy decisions are frozen, and only for evaluation metrics. No result from this experiment may relabel the prior LAC audit as evidence for APS. Dataset, model, cache, map, protocol, implementation, split indices, per-example outcomes, and summaries are hash-recorded for consistency verification.
