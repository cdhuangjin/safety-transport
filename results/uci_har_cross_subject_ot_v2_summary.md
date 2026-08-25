# UCI-HAR cross-subject non-image extension

Source subjects 1--20 train the classifier and supply source calibration. Each of five disjoint target cohorts (subjects 21--22 through 29--30) is split into unlabeled adaptation and labelled evaluation halves. This is a small sensor-domain extension, not a deployment study or a formal conditional-coverage guarantee.

| Method | Target cohorts | Marginal coverage | Worst-bin coverage | Mean set size |
|---|---:|---:|---:|---:|
| global_aps | 5 | 0.9304 | 0.7268 | 1.60 |
| mondrian | 5 | 0.9417 | 0.8675 | 1.51 |
| ot_reweighted | 5 | 0.1603 | 0.0000 | 0.16 |
| safety | 5 | 0.9764 | 0.9320 | 1.89 |

| Paired comparison | Cohorts | Worst-bin difference | Set-size difference |
|---|---:|---:|---:|
| Safety minus global_aps | 5 | +0.2052 | +0.29 |
| Safety minus mondrian | 5 | +0.0645 | +0.38 |
| Safety minus OT reweighted (exploratory) | 5 | +0.9320 | +1.73 |
