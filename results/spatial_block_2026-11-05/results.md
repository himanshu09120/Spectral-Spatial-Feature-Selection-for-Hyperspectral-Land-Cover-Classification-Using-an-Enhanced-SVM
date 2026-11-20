# Measured experiment results

Generated exclusively from saved per-seed measurements. SD uses ddof=1; one-run SD is undefined.

| Protocol | Method | Seeds | Complete | OA mean ± SD | Macro-F1 mean ± SD | Features mean | Fit s mean |
|---|---|---:|---|---:|---:|---:|---:|
| spatial_block | E0 | 5 | True | 0.2936 ± 0.0557 | 0.0502 ± 0.0073 | 1.0 | 0.009 |
| spatial_block | E1 | 5 | True | 0.9583 ± 0.0169 | 0.8755 ± 0.0183 | 270.0 | 3.959 |
| spatial_block | E2 | 5 | True | 0.9608 ± 0.0131 | 0.8848 ± 0.0146 | 44.0 | 1.856 |
| spatial_block | E3 | 5 | True | 0.9744 ± 0.0116 | 0.9159 ± 0.0243 | 26.0 | 1.001 |
| spatial_block | E4 | 5 | True | 0.8917 ± 0.0220 | 0.7248 ± 0.0256 | 6.2 | 0.957 |
| spatial_block | E5 | 5 | True | 0.9619 ± 0.0114 | 0.8770 ± 0.0304 | 18.6 | 0.748 |
| spatial_block | E6 | 5 | True | 0.9478 ± 0.0145 | 0.8391 ± 0.0367 | 18.6 | 21.466 |

Use metrics/per_class_summary.csv for per-class comparisons and metrics/ablation_deltas.csv for paired ablations.
Descriptive full-scene maps include training pixels. Only held-out test predictions determine the reported metrics.
Inspect the saved confusion matrices before writing the analysis. No superiority claim is made automatically.
