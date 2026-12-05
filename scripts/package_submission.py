"""Package only verified deliverables; include data for no-download execution."""
import hashlib,json,shutil,zipfile
from pathlib import Path
import nbformat
from pypdf import PdfReader
from xml.etree import ElementTree as ET
ROOT=Path(__file__).resolve().parents[1]

def build():
 evidence=ROOT/'results/feedback_2026-12-04'
 audit=json.loads((evidence/'audit.json').read_text())
 assert audit['status']=='PASS' and audit['completed_evaluations']==35
 pdf=ROOT/'output/pdf/final_report.pdf'
 pages=len(PdfReader(pdf).pages);assert pages<=10
 deck=ROOT/'output/slides/feedback_revisions.pptx'
 with zipfile.ZipFile(deck) as z:
  pres=ET.fromstring(z.read('ppt/presentation.xml'))
  slides=len(pres.find('{http://schemas.openxmlformats.org/presentationml/2006/main}sldIdLst'))
  assert slides==6
 executed=ROOT/'tmp/Final_Demo.executed.ipynb'
 nb=nbformat.read(executed,as_version=4);nbformat.validate(nb)
 for cell in nb.cells:
  if cell.cell_type=='code':
   assert cell.execution_count is not None
   assert not any(o.output_type=='error' for o in cell.outputs)
 final=nbformat.read(ROOT/'Final_Demo.ipynb',as_version=4)
 assert [c.source for c in nb.cells]==[c.source for c in final.cells], 'Re-execute the latest notebook before packaging'
 shutil.copy2(executed,ROOT/'Final_Demo.ipynb')
 archive=ROOT/'report/archive';archive.mkdir(exist_ok=True)
 old=ROOT/'report/presentation.pptx'
 if old.exists() and not (archive/'presentation_2026-11-20.pptx').exists():shutil.copy2(old,archive/'presentation_2026-11-20.pptx')
 shutil.copy2(deck,old)
 dest=ROOT/'submission';dest.mkdir(exist_ok=True)
 files=[(pdf,'Final_Report.pdf'),(deck,'Feedback_Revisions.pptx'),(ROOT/'Final_Demo.ipynb','Final_Demo.ipynb')]
 for source,name in files:shutil.copy2(source,dest/name)
 instructions=f'''FINAL SUBMISSION - 5 DECEMBER 2026\n\nReport: {pages} pages, single column\nSlides: {slides}\nCode: Final_Demo.ipynb\n\nOpen Final_Demo.ipynb and choose Run All. The notebook asks for no inputs.\nThe ZIP includes data/raw/WHU_Hi_LongKou.mat and its ground-truth MAT file.\nPython 3.11 is the validated kernel. Missing packages install automatically\nand require internet; a prepared environment and bundled data avoid downloads.\nThe default demonstration trains one seed. Full reproduction functions and\nseparate five-seed report evidence are included and clearly labelled.\n\nReview the report, contribution allocation and explanations before submission.\nNo plagiarism or AI-detector score has been measured or guaranteed.\nAI assistance is disclosed in the report.\n'''
 (dest/'READ_ME.txt').write_text(instructions,encoding='utf-8')
 zip_path=dest/'Complete_Submission.zip'
 with zipfile.ZipFile(zip_path,'w',zipfile.ZIP_DEFLATED,compresslevel=1) as z:
  for _,name in files:z.write(dest/name,name)
  z.write(dest/'READ_ME.txt','READ_ME.txt')
  for p in (ROOT/'data/raw').glob('WHU_Hi_LongKou*.mat'):z.write(p,str(p.relative_to(ROOT)))
  for pattern in ['src/*.py','config/*.json','tests/*.py','scripts/*.py','scripts/*.mjs']:
   for p in ROOT.glob(pattern):z.write(p,str(p.relative_to(ROOT)))
  for name in ['README.md','Main.m','IMPLEMENTATION_LOG.md','requirements.txt','requirements-feedback-lock.txt','requirements-report.txt']:
   z.write(ROOT/name,name)
  for folder in [evidence,ROOT/'report/evidence']:
   for p in folder.rglob('*'):
    if p.is_file():z.write(p,str(p.relative_to(ROOT)))
  # Preserve historical block evidence without large fitted model objects.
  for p in (ROOT/'results/spatial_block_2026-11-05').rglob('*'):
   if p.is_file() and 'models' not in p.relative_to(ROOT/'results/spatial_block_2026-11-05').parts:
    z.write(p,str(p.relative_to(ROOT)))
  for folder in [ROOT/'outputs/metrics',ROOT/'outputs/predictions']:
   for p in folder.rglob('*'):
    if p.is_file():z.write(p,str(p.relative_to(ROOT)))
  z.write(ROOT/'outputs/manifest.json','outputs/manifest.json')
  for p in (ROOT/'report/figures/final').glob('*.png'):z.write(p,str(p.relative_to(ROOT)))
  z.write(ROOT/'report/final_report.md','report/final_report.md')
 with zipfile.ZipFile(zip_path) as z:assert z.testzip() is None
 hashes={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in dest.iterdir() if p.is_file() and p.name!='SHA256SUMS.json'}
 (dest/'SHA256SUMS.json').write_text(json.dumps(hashes,indent=2)+'\n')
 print(json.dumps({'report_pages':pages,'slides':slides,'notebook_cells':len(nb.cells),'archive_bytes':zip_path.stat().st_size,'files':list(hashes)},indent=2))
 return dest
if __name__=='__main__':build()
