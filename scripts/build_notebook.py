"""Build a self-contained notebook: embedded source, automatic setup, no prompts."""
import base64, io, json, zipfile
from pathlib import Path
import nbformat as nbf
ROOT=Path(__file__).resolve().parents[1]

def build():
    paths=list((ROOT/'src').glob('*.py'))+[ROOT/'scripts/download_data.py',ROOT/'config/config.json',ROOT/'config/feedback.json']
    archive=io.BytesIO()
    with zipfile.ZipFile(archive,'w',zipfile.ZIP_DEFLATED) as z:
        for path in paths:z.writestr(str(path.relative_to(ROOT)).replace('\\','/'),path.read_bytes())
    payload=base64.b64encode(archive.getvalue()).decode()
    historical={str(seed):json.loads((ROOT/f'report/evidence/pixel/seed_{seed}/E5.json').read_text()) for seed in [7,19,42,73,101]}
    reportdata=json.loads((ROOT/'results/feedback_2026-12-04/submission_data.json').read_text()) if (ROOT/'results/feedback_2026-12-04/submission_data.json').exists() else None
    nb=nbf.v4.new_notebook()
    md=nbf.v4.new_markdown_cell;code=nbf.v4.new_code_cell
    cells=[md('''# Hyperspectral classification: executable feedback demonstration
**Himanshu Sinha (S20240020290), Ghule Yash Mahesh (S20240020288)**

Choose **Run All**. No file chooser, input prompt, account, API key or GPU is required.
The notebook contains its implementation. It finds the two bundled LongKou MAT files automatically or downloads them from the official WHU server if missing. It installs missing scientific dependencies automatically.

The default demonstration trains real models with seed 7, three correlation thresholds, the matched MNF-20 spatial comparison, and the top/bottom holdout. The report uses **five seeds and six thresholds**, stored separately. A full reproduction function is defined below. Runtime depends on CPU speed and first-run downloads.

Tested kernel: Python 3.11.17. Python 3.10–3.12 uses the legacy research package ranges; Python 3.13 selects newer dependency ranges; that branch has not been validated here. Network access is only needed for missing packages or data. The submission ZIP bundles the data.

AI assistance was used for implementation and draft preparation. Dataset and method sources are credited at the end.'''),
    code('''import sys, subprocess, importlib.util
from importlib import metadata
legacy = sys.version_info < (3, 13)
requirements = (["numpy>=1.24,<2", "scipy>=1.10,<1.14", "scikit-learn>=1.3,<1.7", "matplotlib>=3.7,<3.10", "pandas>=2.0,<2.3", "h5py>=3.9,<3.13"] if legacy else ["numpy>=2.1,<3", "scipy>=1.14,<2", "scikit-learn>=1.6,<1.7", "matplotlib>=3.9,<4", "pandas>=2.2,<3", "h5py>=3.12,<4"]) + ["threadpoolctl>=3.1,<4", "joblib>=1.3,<2", "packaging>=23"]
if importlib.util.find_spec("packaging") is None:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-input", "packaging"])
from packaging.requirements import Requirement
missing=[]
for spec in requirements:
    req=Requirement(spec)
    try: ok=metadata.version(req.name) in req.specifier
    except metadata.PackageNotFoundError: ok=False
    if not ok: missing.append(spec)
if missing:
    subprocess.check_call([sys.executable, "-m", "pip", "install", "--no-input", *missing])
print("Python",sys.version.split()[0])
print({Requirement(r).name:metadata.version(Requirement(r).name) for r in requirements})'''),
    md('''## Embedded implementation
This cell unpacks the complete source included inside the notebook into a local working folder. It does not clone a repository or depend on a remote branch. The source can be inspected in that folder. Existing incompatible experiment outputs remain protected by source/data fingerprints.'''),
    code('''import base64, io, zipfile, json, os, shutil
from pathlib import Path
original_folder = Path.cwd()
workspace = original_folder / "FRSS_notebook_work"
workspace.mkdir(exist_ok=True)
SOURCE_ARCHIVE = "'''+payload+'''"
with zipfile.ZipFile(io.BytesIO(base64.b64decode(SOURCE_ARCHIVE))) as archive:
    for member in archive.infolist():
        destination=(workspace/member.filename).resolve()
        if not destination.is_relative_to(workspace.resolve()):
            raise ValueError("Invalid embedded source path")
    archive.extractall(workspace)
sys.path.insert(0,str(workspace))
os.chdir(workspace)
print("Self-contained source:", workspace)
print("Modules:", sorted(p.name for p in (workspace/"src").glob("*.py")))'''),
    md('''## Dataset and automatic validation
The two expected files are `WHU_Hi_LongKou.mat` and `WHU_Hi_LongKou_gt.mat`. Label 0 is background. The local files are checked against their recorded SHA-256 hashes before use.'''),
    code('''from src.data_loader import load_scene, CLASS_NAMES
from src.evaluation import write_json
import hashlib, runpy
raw=workspace/"data/raw"
raw.mkdir(parents=True,exist_ok=True)
expected={"WHU_Hi_LongKou.mat":"4ef90f2222128245b8fc5c9c6003dfc37f43569991190eb32fcc8a3753430634", "WHU_Hi_LongKou_gt.mat":"b5a3634dc31a907ea6e60192ad7cd2b7946453ec57526ea7724941d8c1078178"}
for name in expected:
    dest=raw/name
    if not dest.exists():
        candidates=[original_folder/"data/raw"/name,original_folder.parent/"data/raw"/name,original_folder/name]
        for candidate in candidates:
            if candidate.is_file():
                try: os.link(candidate,dest)
                except OSError: shutil.copy2(candidate,dest)
                break
if not all((raw/name).is_file() for name in expected):
    subprocess.check_call([sys.executable,"scripts/download_data.py"],cwd=workspace)
for name,digest in expected.items():
    if hashlib.sha256((raw/name).read_bytes()).hexdigest()!=digest:
        raise ValueError("Dataset hash mismatch: "+name)
config=json.loads((workspace/"config/config.json").read_text())
cube, labels, observed=load_scene(config["dataset"],workspace)
print(observed)
import pandas as pd
from IPython.display import display
counts=pd.DataFrame({"Class":CLASS_NAMES,"Labelled pixels":[observed["class_counts"][str(i)] for i in range(1,10)]})
display(counts)
del cube  # run() loads its own cube; avoid keeping two full copies.'''),
    md('''## Execute the demonstration
A quick run uses one seed and thresholds 0.90, 0.95 and 0.99. It keeps the 1,000-per-class fitting cap and the four-candidate SVM grid. All fitting and selection are based on training/validation only. The matched MNF comparison uses buffered blocks. The row holdout preserves absent-class warnings in its coverage table.

Completed compatible runs resume. The first execution really fits classifiers; it does not replay the reported scores.'''),
    code('''from src.feedback import run
output=run(root=workspace,quick=True)
summary=pd.read_csv(output/"summary.csv")
for column in ["macro_f1_mean","accuracy_mean"]: summary[column]*=100
display(summary)
print("One seed: SD is undefined (NaN), not zero. These are demonstration results.")'''),
    md('''## Feedback 1: threshold versus validation macro-F1
The test set chooses neither the threshold nor the SVM parameters. The curve below displays validation scores; the preceding summary scores the validation-selected representation on test.'''),
    code('''import matplotlib.pyplot as plt
import numpy as np
from IPython.display import Image as PlotImage
def show_plot(fig):
    buffer=io.BytesIO()
    fig.savefig(buffer,format="png",bbox_inches="tight",dpi=130)
    display(PlotImage(data=buffer.getvalue()))
    plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(11,3.6))
for method,label in [("selected","Selected only"),("selected_spatial","Selected + spatial")]:
    curve=json.loads((output/"spatial_block/seed_7"/f"threshold_{method}_curve.json").read_text())
    axes[0].plot([r["threshold"] for r in curve],[100*r["validation_macro_f1"] for r in curve],"o-",label=label)
axes[0].set(xlabel="Correlation threshold",ylabel="Validation macro-F1 (%)")
axes[0].legend()
axes[1].plot([r["threshold"] for r in curve],[r["band_count"] for r in curve],"o-")
axes[1].set(xlabel="Correlation threshold",ylabel="Retained bands")
plt.tight_layout();show_plot(plt.gcf())'''),
    md('''## Feedback 2: matched MNF-20 spatial comparison
Both models share the fitted MNF transform. The spatial version concatenates the components, their 3×3 means and their 3×3 standard deviations (20 versus 60 inputs).'''),
    code('''mnf=summary[summary.method.isin(["mnf20","mnf20_spatial"])]
display(mnf[["protocol","method","macro_f1_mean","accuracy_mean"]])
plt.figure(figsize=(6,3));plt.bar(mnf.method,mnf.macro_f1_mean,color=["#bb7018","#146b71"])
plt.ylim(0,100);plt.ylabel("Test macro-F1 (%)");plt.tight_layout();show_plot(plt.gcf())'''),
    md('''## Feedback 3: spatial separation and class coverage
The bottom 30% of this scene contains no cotton, sesame or narrow-leaf soybean. Fixed-nine-class macro-F1 counts absent classes as zero; its maximum here is 66.67%. Also show the score over the six present test classes, without treating it as directly comparable to nine-class results.'''),
    code('''from sklearn.metrics import f1_score
coverage=json.loads((output/"row_holdout/seed_7/coverage.json").read_text())
display(pd.DataFrame(coverage).rename(index={str(i):CLASS_NAMES[i-1] for i in range(1,10)}))
row=np.load(output/"row_holdout/seed_7/selected_spatial_095_predictions.npz")
print("Nine-class macro-F1:",100*f1_score(row["truth"],row["prediction"],labels=np.arange(1,10),average="macro",zero_division=0))
print("Present-class macro-F1:",100*f1_score(row["truth"],row["prediction"],labels=np.unique(row["truth"]),average="macro",zero_division=0))
print("Test classes:",np.unique(row["truth"]))'''),
    md('''## Feedback 4: explain the original low precision
The following original five-seed confusion matrices are embedded as historical evidence. These are labelled separately from the models fitted above. A pixel may recur in multiple test splits.'''),
    code('''historical = json.loads('''+repr(json.dumps(historical))+''')
pooled=sum(np.asarray(r["confusion_matrix"]) for r in historical.values())
rows=[]
for j in [4,8]:
    tp=int(pooled[j,j]);fp=int(pooled[:,j].sum()-tp)
    rows.append({"Class":CLASS_NAMES[j],"True positives":tp,"False positives":fp,"Pooled precision (%)":100*tp/(tp+fp),"False positives from broad-leaf soybean":int(pooled[3,j]),"Broad-leaf share of false positives (%)":100*pooled[3,j]/fp})
display(pd.DataFrame(rows))
print("Mean per-seed precision and pooled precision are different aggregations.")'''),
    md('''## Five-seed report evidence and full reproduction
The embedded summary below records the full five-seed run. It is not the output of the quick demonstration. `reproduce_feedback_study()` executes all feedback experiments with the six-threshold plan. `reproduce_original_baselines()` executes E0–E6 on both original protocols in a new output directory. These functions never prompt for input and never overwrite historical evidence.'''),
    code('''full_report_evidence = json.loads('''+repr(json.dumps(reportdata))+''')
if full_report_evidence is not None:
    display(pd.DataFrame(full_report_evidence["summary"]))
def reproduce_feedback_study():
    return run(root=workspace,quick=False)
def reproduce_original_baselines():
    baseline=json.loads((workspace/"config/config.json").read_text())
    baseline.update(protocols=["pixel","spatial_block"],output_dir="results/baseline_reproduction")
    baseline["execution"]["resume"]=True
    path=workspace/"config/notebook_baselines.json"
    path.write_text(json.dumps(baseline,indent=2))
    subprocess.check_call([sys.executable,"-m","src.main","--config",str(path),"--run","--allow-training"],cwd=workspace)
print("Full reproduction functions are ready. Default Run All has completed the real one-seed demonstration.")'''),
    md('''## Sources
1. X. Hu et al., *WHU-Hi*, arXiv:2012.13920v2: https://arxiv.org/abs/2012.13920
2. Official dataset and class counts: https://rsidea.whu.edu.cn/e-resource_WHUHi_sharing.htm
3. C.-C. Chang and C.-J. Lin, *LIBSVM*, 2011: https://www.csie.ntu.edu.tw/~cjlin/papers/libsvm.pdf
4. A. A. Green et al., MNF, 1988: https://doi.org/10.1109/36.3001

Implementation and measured evidence: the source embedded above and the accompanying project archive. New demo results are written under `FRSS_notebook_work/results/feedback_demo`.
''')]
    nb.cells=cells
    nb.metadata={'kernelspec':{'name':'python3','display_name':'Python 3','language':'python'},'language_info':{'name':'python','version':'3.11'}}
    nbf.validate(nb)
    dest=ROOT/'Final_Demo.ipynb';nbf.write(nb,dest)
    print(dest,len(cells),'cells')
    return dest
if __name__=='__main__':build()
