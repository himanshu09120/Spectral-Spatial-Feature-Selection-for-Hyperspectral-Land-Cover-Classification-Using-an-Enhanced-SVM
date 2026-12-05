import os
from pathlib import Path
import nbformat
from nbclient import NotebookClient
root=Path(__file__).resolve().parents[1]
os.environ['JUPYTER_PATH']=str(root/'tmp/jupyter')
os.environ['JUPYTER_RUNTIME_DIR']=str(root/'tmp/jupyter/runtime')
os.environ['IPYTHONDIR']=str(root/'tmp/ipython')
nb=nbformat.read(root/'Final_Demo.ipynb',as_version=4)
client=NotebookClient(nb,timeout=3600,kernel_name='frss-local',resources={'metadata':{'path':str(root/'tmp/notebook-clean')}})
client.execute()
nbformat.write(nb,root/'tmp/Final_Demo.executed.ipynb')
print('NOTEBOOK EXECUTED:',len(nb.cells),'cells; no errors')
