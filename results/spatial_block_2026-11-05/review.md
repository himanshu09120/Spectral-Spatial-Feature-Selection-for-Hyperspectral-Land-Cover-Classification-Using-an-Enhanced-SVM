# Code review and leakage correction

Reviewed the data loader, every fitting and prediction path in src/, classifier construction, Fisher/correlation implementation, PCA/MNF implementation, spatial features, metrics, figures, reporting, CLI/configuration, MATLAB launcher, protocol/audit scripts and tests. Repository-wide search located no additional production fitting paths outside src/experiment.py and src/preprocessing.py.

## Findings and changes

- The default stratified pixel protocol shared local measurements between train/validation/test windows. It is now an explicit historical reproduction option; spatial_block is the default.
- The prior block implementation used scipy's default cross erosion. Square erosion now matches square feature support, and a runtime dilation check rejects diagonal as well as axial overlap. The check uses the entire training pool, not just the capped subset.
- Unconstrained block allocation omitted classes for three original seeds. The new first-feasible assignment rule preserves fixed seeds and geometry, uses only label coverage, and records accepted attempt numbers/block IDs. Its conditioning on the label map is disclosed.
- All splits and MNF pair feasibility are checked before the first classifier fit. The full-scene descriptive figures are delayed until after evaluation.
- Existing learned preprocessing was already fitted on capped training rows. It remains so and is refitted for each new spatial seed. New perturbation tests cover scaler statistics, Fisher scores, correlation-pruned ordering, PCA/MNF components, MNF covariance, post-reduction scaling and spatial training feature values when all held-out supports and labels change.
- Model selection continues to use only validation macro-F1, deterministic ties and the already-fitted winning model. A regression checks that test prediction is called exactly once, after every validation candidate, and cannot determine the selected parameters.
- Audit reconstruction verifies dataset/source fingerprints, split identity, pairwise support disjointness, all-class coverage, training-only adjacent MNF pairs, validation winner and independently recomputed test metrics.
- Original report/evidence files are untouched. New metrics, predictions, models, split diagnostics, logs, manifest, source snapshot and comparison are isolated in this folder.

## Scope of isolation

Loading the cube for validation and computing fixed local statistics is not a fitted transform. The spatial supports used by training, validation and test are disjoint, including unlabelled neighbouring measurements. The model never receives a held-out support while fitting. Test labels are inspected for coverage during partition design and then used for scoring; this is explicitly a stratified geographic evaluation, not a label-blind deployment simulation.

Per-method test scoring happens after that method's full predeclared validation search. Test results do not feed later methods or seeds. The experiment grid is fixed in the manifest before any fitting. Full-scene maps are descriptive and do not feed model selection or reported test metrics.

## Remaining limitations

Blocks from one scene are not independent new scenes. A two-pixel buffer prevents direct 3x3 sharing but does not estimate or eliminate the spatial autocorrelation range. Coverage constraints, buffer exclusions, class proportions and capped sample counts differ from historical pixel evaluation. Compare aggregate means descriptively; do not interpret deltas as a controlled causal estimate of leakage inflation. The prior report/PDF/slides remain historical artifacts.
