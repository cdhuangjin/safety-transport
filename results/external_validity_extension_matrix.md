# External-validity extension matrix

Audit date: 2026-08-25. This matrix distinguishes completed evidence from datasets that are absent locally or require a new task pipeline. It is not evidence that an unrun extension has been completed.

| Shift family | Candidate dataset / task | Local data status | Compatible pipeline status | Minimum run design | Claim supported if completed |
|---|---|---|---|---|---|
| Corruption | CIFAR-10-C / CIFAR-100-C | Present | Completed | Frozen main protocol | Robustness only to these corruption families. |
| Natural rendition | ImageNet-R | Present | Completed | Five target splits | Robustness only to this rendition shift. |
| Label shift | CIFAR-100-C class subset (`mod 5 = 0`) | Present | Completed controlled stress test | 2 corruptions × 3 severities × 3 seeds | Controlled class-prevalence/subset stress test, not real unlabeled deployment. |
| Semantic/adversarial | ImageNet-A | Absent | ImageNet evaluator could be adapted | 3 target splits, shared ImageNet source calibration | Semantic-shift evidence for ImageNet-A only. |
| Semantic/contextual | ObjectNet | Absent | Label mapping and evaluator required | Fixed official mapping; 3 target splits | ObjectNet-specific semantic/contextual shift evidence. |
| Style/domain | PACS | Absent | New multi-domain classifier/protocol required | Leave-one-domain-out; 3 seeds per target domain | Visual style/domain generalization only. |
| Broad style/domain | DomainNet | Absent | New multi-domain classifier/protocol required | At least 3 diverse target domains; fixed source mixture | DomainNet-specific style/domain evidence. |
| Temporal/real-world | WILDS (for example FMoW or iWildCam) | Absent | New dataset-specific model and split code required | Official temporal split, three seeds | Dataset-specific temporal/deployment evidence. |
| Driving deployment | BDD100K | Present | No classification conformal pipeline in this project | Choose detection or classification endpoint; implement task-appropriate set metric and unlabeled target split | Small real-world driving-domain demonstration only. |
| Non-image sensor activity | UCI-HAR smartphone inertial activity recognition | Downloaded from official UCI source; third-party data not redistributed | Completed | Source subjects 1--20; five disjoint two-subject target cohorts; unlabeled adaptation/evaluation half-splits | Cross-subject smartphone-sensor evidence only; not a clinical, automotive, temporal, or deployment study. |
| Text classification | AG News | Resource may be available separately; no data are distributed here | A new multi-class text classifier and a pre-registered source-target mechanism are required | Define and document a defensible temporal/source shift before use | Text-modality evidence only, conditional on a defensible shift definition. |
| Tabular classification | Adult | Resource may be available separately; no data are distributed here | A new tabular classifier and a pre-registered shift definition are required | Define a subgroup or temporal mechanism before use | Tabular evidence only, not a general demographic-fairness claim. |
| Network-security deployment | UNSW IoT Botnet | Resource may be available separately; no data are distributed here | Schema and split provenance must be audited before use | Document the official schema and any class-balancing rule | Potential deployment evidence only after a full provenance audit; do not treat a rebalanced run as a natural deployment shift. |

## Priority and acceptance criteria

1. **ImageNet-A or ObjectNet:** acquire the official data and label mapping; run the existing ImageNet output-space evaluator with identical Global APS, Mondrian APS and Safety Transport definitions. Keep the 1000-class set-size convention explicit.
2. **BDD100K:** decide the endpoint before implementation. Object detection cannot reuse image-classification set size; it needs a per-object or per-image uncertainty-set definition, a matched Global baseline, and a declared downstream metric.
3. **Non-image UCI-HAR:** completed with the same probability-derived fused proxy, but this is a new modality-specific protocol rather than evidence for text, tabular, medical-imaging or real-world deployment shifts. The preliminary UCI Sentiment attempt is retained as an excluded negative feasibility artifact because its binary 90%-coverage protocol produced complete two-class sets for every method.

Each extension produces a separate configuration, seed-level records, source-data table, and a statement of the exact shift mechanism it tests. UCI-HAR is now included in the updated cross-domain table but remains explicitly marked as a small supplementary extension.
