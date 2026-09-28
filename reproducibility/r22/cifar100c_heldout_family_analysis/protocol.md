# 2026-09-23 CIFAR-100-C held-out corruption-family confirmation

Before any predictions from these families are evaluated, freeze the
500-label proxy-bin audit rule selected by the prior eight-family screen.

- **New held-out families:** elastic transform, frost, Gaussian blur, glass
  blur, pixelate, saturate, spatter, speckle noise, zoom blur. Severities 1,
  3, 5 give 27 condition cells. The source checkpoint, source calibration
  split, architecture and transforms stay fixed at the preceding seed-5
  CIFAR-100 experiment. These families were not used to choose the 500-label
  rule. The same CIFAR test images recur under different corruptions, so the
  cells remain statistically dependent.
- Cache every condition's 10,000 predictions. First 2,500 are adaptation;
  last 7,500 are evaluation. Source Global APS, source Mondrian, original
  unlabeled Safety, ordinary target-bin APS, 500-label certified target-bin
  APS, and 500-label certified target-global APS are the comparators.
- The target-bin rule is exactly: four source+adaptation fused-proxy bins,
  sparse-bin merge if adaptation count <50, proportional 500-label audit
  allocation using adaptation bin counts only, one-sided 95% simultaneous
  binomial ranks with delta/number-of-bins, 90% desired coverage. Query
  positions are deterministic pseudorandom within bins; evaluation labels
  never affect policy fitting.
- Primary confirmation requires at least 23/27 cells with certified target
  worst-bin observed coverage >=90%, at least 23/27 cells with smaller sets
  than Safety, and mean certified set size <=50/100 classes. Report all cells,
  including failures. This empirical criterion is distinct from a formal
  familywise guarantee across all 27 conditions.
- Save fit thresholds before evaluation, retain per-example outcomes and
  independent recomputation. This screen still uses 500 target labels per
  condition; claims must state that cost explicitly.
