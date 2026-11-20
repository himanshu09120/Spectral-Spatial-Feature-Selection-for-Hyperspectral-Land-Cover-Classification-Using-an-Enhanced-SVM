# Spatial block rerun and historical comparison

Real WHU-Hi-LongKou rerun, 5 November 2026. All values below come from saved measurements. The historical random-pixel results were read from report/evidence/summary.csv, not rerun or modified.

Seeds: [7, 19, 42, 73, 101]. Independent prediction audit: PASS, 35 evaluations and 155 candidate fits.

Reconstructing the historical splits shows that 45.84–46.33% of test 3×3 windows overlap at least one capped-training 3×3 window. The corresponding overlap is zero in every corrected split. This geometric diagnostic does not rerun the historical classifiers or estimate a causal performance penalty.

## Protocol fixed before training

40×40 blocks, 70/15/15 fractions by block count, square erosion of two pixels on every partition side. The first seeded block permutation retaining at least 20 labelled pixels of every class in each partition is accepted (maximum 1,000 attempts). This uses labels for coverage only, never spectra or model scores. All five seeds are retained; no score-based seed replacement or class removal occurs. The union of all 3×3 feature footprints is explicitly checked for pairwise disjointness, including diagonals. One pixel of square erosion on each side would suffice for 3×3 windows; two are used conservatively.

Standardization, Fisher scores, correlation pruning, PCA, MNF signal/noise covariance and component scaling are fitted anew per seed using only the capped training rows. Both MNF noise-pair endpoints are in that set. Spatial statistics are fixed local measurement functions, with disjoint support across partitions. No whole-scene normalization is used for classification. Validation macro-F1 alone selects configurations; the winning already-fitted model is evaluated once on test. There is no train+validation refit. The same original cap (1,000/class), candidate grid, correlation threshold and MNF settings are retained.

## Measured comparison

Percent, mean ± sample SD across five seeds. Delta is spatial minus historical pixel mean, in percentage points.

| Method | Pixel OA | Spatial OA | Pixel macro-F1 | Spatial macro-F1 | F1 delta |
|---|---:|---:|---:|---:|---:|
| E0 | 32.785 ± 0.000 | 29.360 ± 5.566 | 5.487 ± 0.000 | 5.018 ± 0.729 | -0.468 |
| E1 | 96.967 ± 0.189 | 95.832 ± 1.686 | 93.243 ± 0.362 | 87.553 ± 1.828 | -5.691 |
| E2 | 97.200 ± 0.263 | 96.084 ± 1.309 | 94.026 ± 0.444 | 88.482 ± 1.461 | -5.545 |
| E3 | 98.384 ± 0.270 | 97.438 ± 1.156 | 96.665 ± 0.365 | 91.588 ± 2.433 | -5.077 |
| E4 | 89.825 ± 0.290 | 89.175 ± 2.201 | 77.947 ± 0.414 | 72.480 ± 2.557 | -5.466 |
| E5 | 97.131 ± 0.201 | 96.189 ± 1.144 | 92.936 ± 0.476 | 87.695 ± 3.042 | -5.241 |
| E6 | 95.353 ± 0.148 | 94.780 ± 1.453 | 89.254 ± 0.188 | 83.907 ± 3.665 | -5.347 |

## Partition feasibility and exclusions

| Seed | Accepted attempt | Capped train | Train pool | Validation | Test | Excluded labelled | Min test class | MNF pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 7 | 16 | 9000 | 133073 | 25932 | 24745 | 20792 | 290 | 4529 |
| 19 | 24 | 9000 | 133047 | 26067 | 25578 | 19850 | 53 | 4224 |
| 42 | 1 | 8720 | 134035 | 25376 | 25056 | 20075 | 463 | 4055 |
| 73 | 16 | 9000 | 133374 | 26113 | 25090 | 19965 | 38 | 3802 |
| 101 | 1 | 8656 | 134163 | 24268 | 25677 | 20434 | 324 | 3903 |

## Limitations

These are interspersed blocks within one scene, not an independent scene or a single contiguous geographic holdout. Nonoverlapping 3×3 windows remove direct measurement sharing but do not remove longer-range spatial autocorrelation. A two-pixel buffer is not an empirically estimated correlation range.

Coverage-constrained randomization conditions on the full label map, as stratification does; test labels are used for split design and final scoring, never fitted preprocessing or hyperparameter selection. Thus this is not blind geographic deployment. Small or spatially clustered classes make unconstrained blocks infeasible. The feasibility rule was fixed before rerunning models; class proportions and retained pixel fractions vary by seed.

The test pixels differ between protocols. Deltas are descriptive comparisons, not paired per-pixel effects or a causal estimate of leakage inflation. Five seeds reuse the same scene and are not five independent datasets. Buffer exclusions change class composition; some seeds have fewer than 1,000 available training pixels for a class. Historical pixel metrics retain neighbourhood overlap and should not be treated as geographic generalization estimates.

MNF's neighbouring-pixel noise estimator may include signal edges. Strict correlation pruning may retain fewer bands than the requested grid, invoking the existing predeclared fallback. Full-scene prediction maps include training pixels and are descriptive only. No choices were revised after viewing these test results.

## Reproduce and inspect

```powershell
.venv/Scripts/python.exe -m src.main --run --allow-training
.venv/Scripts/python.exe scripts/audit_results.py --output results/spatial_block_2026-11-05
.venv/Scripts/python.exe scripts/compare_spatial_results.py --output results/spatial_block_2026-11-05
```

Use a fresh output_dir for changed code/configuration. Compatible completed runs resume. The manifest stores data hashes, source fingerprint, environment and exact configuration. See metrics/per_seed.csv, metrics/per_class_summary.csv, class_coverage.csv, per-seed spatial_audit.json, saved test predictions, fitted models, and audit.json for the evidence.
