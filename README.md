# Hyperspectral land-cover classification: final submission

**Deadline in the latest instructor notice: 5 December 2026, 11:55 pm IST.**

## Start here

Open **`Final_Demo.ipynb`** in Jupyter or a compatible notebook environment and choose **Run All**. No input prompts, file chooser, API key or GPU are required. The notebook embeds its source, locates bundled data automatically, and installs missing packages. If the two MAT files are absent, it downloads them from the official WHU source.

The default demonstration trains real models for seed 7, compares three correlation thresholds, compares MNF-20 with MNF-20 plus 3 × 3 statistics, and runs a buffered top/bottom holdout. The report uses a separate **five-seed, six-threshold** experiment. The notebook labels these separately and provides `reproduce_feedback_study()` and `reproduce_original_baselines()` for full runs. Runtime depends on CPU speed; the complete study takes substantially longer than the demonstration.

Use Python 3.11 for the closest match to the validated environment. A prepared environment and the bundled dataset avoid downloads. Internet access is required if packages or data are missing. Run one experiment process at a time on machines with limited memory.

## Deliverables

- `output/pdf/final_report.pdf`: eight-page single-column IEEE-style report.
- `Final_Demo.ipynb`: self-contained executable notebook.
- `report/presentation.pptx`: six-slide deck explaining the response to each instructor comment.
- `submission/Complete_Submission.zip`: all three deliverables with bundled data, source and measured evidence.

Figures are generated from saved project results. The report credits the dataset and established methods and discloses AI assistance. No plagiarism or AI-detector percentage has been measured or guaranteed. Team members should verify the text, contribution allocation and explanations before submission.

## Feedback addressed

| Instructor comment | Implementation and evidence |
|---|---|
| Threshold 0.95 keeps only six bands | Six prespecified thresholds from 0.80 to 0.995; validation macro-F1 and retained-band curves for selected-only and spatial SVM |
| Add spatial features to MNF-20 | Matched 20-component MNF with and without 3 × 3 mean/std features; same training set, transform and SVM grid |
| Use spatially separated train/test | Existing buffered 40 × 40 blocks plus a new top-70%/bottom-30% row holdout, with explicit class coverage |
| Explain low precision for narrow-leaf soybean and mixed weed | Per-class precision/recall and pooled directed false-positive counts from original predictions |

The bottom test region contains no cotton, sesame or narrow-leaf soybean. The report therefore distinguishes fixed-nine-class macro-F1 from the score over six classes with test support. The block comparison preserves all nine classes.

## Python execution

The local verified environment is `.venv-final` (Python 3.11). To prepare a new checkout:

```powershell
py -3.11 -m venv .venv-final
.venv-final/Scripts/python.exe -m pip install -r requirements.txt
.venv-final/Scripts/python.exe scripts/download_data.py
.venv-final/Scripts/python.exe -m src.feedback
```

`python -m src.feedback --quick` runs the one-seed demonstration. `python -m src.feedback` runs the full feedback plan in `config/feedback.json`. Completed compatible methods resume. Source, data or runtime differences cause an explicit incompatibility error rather than mixing results; use a fresh output directory for a changed experiment.

For a fresh E0–E6 baseline reproduction on both protocols:

```powershell
.venv-final/Scripts/python.exe -m src.main --config config/reproduce.json --run --allow-training
```

`Main.m` remains available as a MATLAB launcher for this baseline reproduction. The notebook is the submission's standalone entry point. MATLAB execution of the updated launcher has not been newly verified.

## Evidence and audits

- `report/evidence/`: original random-pixel metrics and selection records.
- `results/spatial_block_2026-11-05/`: historical buffered-block experiment, predictions and source snapshot.
- `results/feedback_2026-12-04/`: feedback study, begun 4 December and resumed 5 December; splits, candidate audits, predictions, source/data/runtime fingerprint and aggregate tables.
- `scripts/audit_feedback.py`: reconstructs splits, checks spatial support separation and MNF pairs, verifies validation-selected parameters, and recalculates test metrics from predictions.
- `scripts/recheck_historical_metrics.py`: recalculates historical metrics without asserting that the current source/runtime fingerprint equals the historical one. It requires the local original `outputs/` predictions as well as the committed block bundle.

The historical strict `scripts/audit_results.py` checks an exact execution fingerprint. An updated checkout or different package versions can fail that check even when saved predictions reproduce the metrics. Preserve the historical manifest and source snapshot; do not rewrite their fingerprints.

```powershell
.venv-final/Scripts/python.exe -m unittest discover -s tests -v
.venv-final/Scripts/python.exe scripts/audit_feedback.py
.venv-final/Scripts/python.exe scripts/build_feedback_figures.py
.venv-final/Scripts/python.exe scripts/build_final_report.py
.venv-final/Scripts/python.exe scripts/build_notebook.py
```

The figure/report scripts require completed full-study evidence. PDF generation also needs `requirements-report.txt`. Notebook generation and execution verification use `nbformat`, `nbclient` and `ipykernel`. The PowerPoint builder uses the Codex bundled Artifact Tool; the delivered deck is an ordinary editable PPTX.

## Scientific interpretation

All experiments use one scene. Buffered supports prevent direct 3 × 3 measurement overlap but do not establish independent-scene generalization. Five-seed SD describes split sensitivity. The contiguous row test is fixed across seeds. Validation selects the correlation threshold and SVM parameters; test results do not tune them. “Enhanced SVM” refers to its feature representation, not a new SVM objective.

Sources: [WHU-Hi paper](https://arxiv.org/abs/2012.13920), [official dataset](https://rsidea.whu.edu.cn/e-resource_WHUHi_sharing.htm), [LIBSVM](https://www.csie.ntu.edu.tw/~cjlin/papers/libsvm.pdf), [MNF](https://doi.org/10.1109/36.3001), [Random Forests](https://www.stat.berkeley.edu/~breiman/randomforest2001.pdf).
