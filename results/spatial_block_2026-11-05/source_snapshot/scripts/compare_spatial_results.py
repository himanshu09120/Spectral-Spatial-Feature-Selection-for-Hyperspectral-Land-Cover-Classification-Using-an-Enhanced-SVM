"""Report audited spatial reruns against immutable historical random-pixel metrics."""
import argparse
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np
import pandas as pd
from scipy.ndimage import binary_dilation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.main import file_hash
from src.evaluation import write_json
from src.data_loader import read_array
from src.preprocessing import make_split


def report(output):
    audit = json.loads((output / "audit.json").read_text())
    if audit["status"] != "PASS":
        raise ValueError("Audit must pass before reporting")
    manifest = json.loads((output / "manifest.json").read_text())
    config = manifest["config"]
    historical_manifest = json.loads((ROOT / "report/evidence/manifest.json").read_text())
    historical_config = historical_manifest["config"]
    if manifest["dataset_files_sha256"] != historical_manifest["dataset_files_sha256"]:
        raise ValueError("Historical and rerun datasets differ")
    for key in ("dataset", "seeds", "split", "train_cap_per_class", "band_counts", "component_counts",
                "correlation_threshold", "spatial_window", "mnf", "svm", "random_forest"):
        if config[key] != historical_config[key]:
            raise ValueError(f"This comparison template requires the historical {key}; document changed designs separately")
    if config["protocols"] != ["spatial_block"] or config["spatial_block"] != {
            "block_size": 40, "buffer": 2, "max_assignment_attempts": 1000, "min_class_pixels": 20}:
        raise ValueError("This report describes the predeclared 40-pixel buffered block design only")
    labels, _ = read_array(ROOT / historical_config["dataset"]["labels_path"], None, 2)
    overlap = []
    for seed in historical_config["seeds"]:
        split = make_split(labels, historical_config, seed, "pixel")
        record = {"seed": seed}
        for name in ("train", "train_pool"):
            mask = np.zeros(labels.shape, bool)
            mask.ravel()[split[name]] = True
            centres = binary_dilation(mask, structure=np.ones((5, 5), bool)).ravel()
            for heldout in ("validation", "test"):
                count = int(centres[split[heldout]].sum())
                record[f"{heldout}_windows_overlapping_{name}"] = {
                    "count": count, "total": len(split[heldout]), "fraction": count / len(split[heldout])}
        overlap.append(record)
    write_json(output / "historical_overlap_diagnostic.json", {
        "description": "Reconstructed historical pixel splits; exact Chebyshev distance <=2 criterion for two 3x3 windows. No model rerun.",
        "records": overlap})
    overlap_rates = [r["test_windows_overlapping_train"]["fraction"] for r in overlap]
    baseline_path = ROOT / "report/evidence/summary.csv"
    baseline = pd.read_csv(baseline_path).query("protocol == 'pixel'")
    spatial = pd.read_csv(output / "metrics/summary.csv")
    if not spatial.complete.all() or set(spatial.method) != {f"E{i}" for i in range(7)}:
        raise ValueError("Require all seven methods and all configured seeds")
    comparison = baseline.merge(spatial, on="method", suffixes=("_pixel", "_spatial"))
    for metric in ("accuracy", "macro_f1", "macro_recall"):
        comparison[f"delta_{metric}_percentage_points"] = 100 * (
            comparison[f"{metric}_mean_spatial"] - comparison[f"{metric}_mean_pixel"])
    comparison.to_csv(output / "comparison.csv", index=False)
    write_json(output / "baseline_provenance.json", {
        "path": str(baseline_path.relative_to(ROOT)), "sha256": file_hash(baseline_path),
        "historical_fingerprint": json.loads((ROOT / "report/evidence/manifest.json").read_text())["fingerprint"],
        "baseline_rerun": False, "spatial_fingerprint": manifest["fingerprint"]})
    lines = ["# Spatial block rerun and historical comparison", "",
        "Real WHU-Hi-LongKou rerun, 5 November 2026. All values below come from saved measurements. "
        "The historical random-pixel results were read from report/evidence/summary.csv, not rerun or modified.", "",
        f"Seeds: {config['seeds']}. Independent prediction audit: PASS, "
        f"{audit['completed_method_seed_results']} evaluations and {audit['candidate_fits']} candidate fits.", "",
        f"Reconstructing the historical splits shows that {100*min(overlap_rates):.2f}–{100*max(overlap_rates):.2f}% "
        "of test 3×3 windows overlap at least one capped-training 3×3 window. "
        "The corresponding overlap is zero in every corrected split. This geometric diagnostic does not rerun "
        "the historical classifiers or estimate a causal performance penalty.", "",
        "## Protocol fixed before training", "",
        "40×40 blocks, 70/15/15 fractions by block count, square erosion of two pixels on every partition side. "
        "The first seeded block permutation retaining at least 20 labelled pixels of every class in each partition "
        "is accepted (maximum 1,000 attempts). This uses labels for coverage only, never spectra or model scores. "
        "All five seeds are retained; no score-based seed replacement or class removal occurs. "
        "The union of all 3×3 feature footprints is explicitly checked for pairwise disjointness, including diagonals. "
        "One pixel of square erosion on each side would suffice for 3×3 windows; two are used conservatively.", "",
        "Standardization, Fisher scores, correlation pruning, PCA, MNF signal/noise covariance and component scaling "
        "are fitted anew per seed using only the capped training rows. Both MNF noise-pair endpoints are in that set. "
        "Spatial statistics are fixed local measurement functions, with disjoint support across partitions. "
        "No whole-scene normalization is used for classification. Validation macro-F1 alone selects configurations; "
        "the winning already-fitted model is evaluated once on test. There is no train+validation refit. "
        "The same original cap (1,000/class), candidate grid, correlation threshold and MNF settings are retained.", "",
        "## Measured comparison", "",
        "Percent, mean ± sample SD across five seeds. Delta is spatial minus historical pixel mean, in percentage points.", "",
        "| Method | Pixel OA | Spatial OA | Pixel macro-F1 | Spatial macro-F1 | F1 delta |",
        "|---|---:|---:|---:|---:|---:|"]
    for r in comparison.itertuples():
        lines.append(f"| {r.method} | {100*r.accuracy_mean_pixel:.3f} ± {100*r.accuracy_std_pixel:.3f} | "
            f"{100*r.accuracy_mean_spatial:.3f} ± {100*r.accuracy_std_spatial:.3f} | "
            f"{100*r.macro_f1_mean_pixel:.3f} ± {100*r.macro_f1_std_pixel:.3f} | "
            f"{100*r.macro_f1_mean_spatial:.3f} ± {100*r.macro_f1_std_spatial:.3f} | "
            f"{r.delta_macro_f1_percentage_points:+.3f} |")
    lines += ["", "## Partition feasibility and exclusions", "",
        "| Seed | Accepted attempt | Capped train | Train pool | Validation | Test | Excluded labelled | Min test class | MNF pairs |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    coverage = []
    for seed in config["seeds"]:
        folder = output / "metrics/spatial_block" / f"seed_{seed}"
        info = json.loads((folder / "spatial_audit.json").read_text())
        counts = json.loads((folder / "split_counts.json").read_text())
        with np.load(folder / "mnf_diagnostics.npz") as mnf:
            pairs = len(mnf["noise_pairs"])
        totals = {k: sum(v.values()) for k, v in counts.items()}
        lines.append(f"| {seed} | {info['assignment_attempt']} | {totals['train']} | {totals['train_pool']} | "
            f"{totals['validation']} | {totals['test']} | {info['excluded_labelled_pixels']} | "
            f"{min(counts['test'].values())} | {pairs} |")
        for partition, values in counts.items():
            coverage.extend(dict(seed=seed, partition=partition, class_id=int(c), pixels=n) for c, n in values.items())
        with np.load(folder / "split_indices.npz") as split:
            canvas = np.zeros(config["dataset"]["expected_shape"][:2], dtype=np.uint8)
            for value, name in enumerate(("train_pool", "validation", "test"), 1):
                canvas.ravel()[split[name]] = value
        fig, ax = plt.subplots(figsize=(5, 7))
        ax.imshow(canvas, cmap=ListedColormap(["#eeeeee", "#2878b5", "#efa536", "#bd3b53"]), vmin=0, vmax=3)
        ax.set(title=f"Seed {seed}: blue train, orange validation, red test\nGrey: background / buffer exclusion",
               xlabel="Column", ylabel="Row")
        fig.tight_layout()
        fig.savefig(output / f"split_seed_{seed}.png", dpi=150)
        plt.close(fig)
    pd.DataFrame(coverage).to_csv(output / "class_coverage.csv", index=False)
    lines += ["", "## Limitations", "",
        "These are interspersed blocks within one scene, not an independent scene or a single contiguous geographic holdout. "
        "Nonoverlapping 3×3 windows remove direct measurement sharing but do not remove longer-range spatial autocorrelation. "
        "A two-pixel buffer is not an empirically estimated correlation range.", "",
        "Coverage-constrained randomization conditions on the full label map, as stratification does; test labels are used "
        "for split design and final scoring, never fitted preprocessing or hyperparameter selection. Thus this is not "
        "blind geographic deployment. Small or spatially clustered classes make unconstrained blocks infeasible. "
        "The feasibility rule was fixed before rerunning models; class proportions and retained pixel fractions vary by seed.", "",
        "The test pixels differ between protocols. Deltas are descriptive comparisons, not paired per-pixel effects or "
        "a causal estimate of leakage inflation. Five seeds reuse the same scene and are not five independent datasets. "
        "Buffer exclusions change class composition; some seeds have fewer than 1,000 available training pixels for a class. "
        "Historical pixel metrics retain neighbourhood overlap and should not be treated as geographic generalization estimates.", "",
        "MNF's neighbouring-pixel noise estimator may include signal edges. Strict correlation pruning may retain fewer "
        "bands than the requested grid, invoking the existing predeclared fallback. Full-scene prediction maps include "
        "training pixels and are descriptive only. No choices were revised after viewing these test results.", "",
        "## Reproduce and inspect", "", "```powershell",
        ".venv/Scripts/python.exe -m src.main --run --allow-training",
        f".venv/Scripts/python.exe scripts/audit_results.py --output {output.relative_to(ROOT).as_posix()}",
        f".venv/Scripts/python.exe scripts/compare_spatial_results.py --output {output.relative_to(ROOT).as_posix()}",
        "```", "", "Use a fresh output_dir for changed code/configuration. Compatible completed runs resume. "
        "The manifest stores data hashes, source fingerprint, environment and exact configuration. "
        "See metrics/per_seed.csv, metrics/per_class_summary.csv, class_coverage.csv, per-seed spatial_audit.json, "
        "saved test predictions, fitted models, and audit.json for the evidence.", ""]
    (output / "comparison.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / "results/spatial_block_2026-11-05")
    report(parser.parse_args().output.resolve())
