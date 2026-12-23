"""Execute NB13 in the calling Python environment and persist its real outputs."""
from pathlib import Path
import os
import sys

from jupyter_client import KernelManager
from nbclient import NotebookClient
import nbformat


root = Path(__file__).resolve().parents[1]
os.environ['IPYTHONDIR'] = str(root/'.venv/ipython')
os.environ['JUPYTER_RUNTIME_DIR'] = str(root/'.venv/jupyter_runtime')
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[variable] = '2'
Path(os.environ['IPYTHONDIR']).mkdir(parents=True,exist_ok=True)
Path(os.environ['JUPYTER_RUNTIME_DIR']).mkdir(parents=True,exist_ok=True)
path = root/'notebooks/13_baseline_ml_evaluation_v2.ipynb'
notebook = nbformat.read(path,as_version=4)
manager = KernelManager(kernel_name='python3')
# Use this project's venv without installing a global kernelspec.
manager.kernel_spec.argv = [sys.executable,'-m','ipykernel_launcher','-f','{connection_file}']
client = NotebookClient(notebook,km=manager,timeout=2400,
                        resources={'metadata':{'path':str(root)}})


def log_cell(cell,cell_index,**kwargs):
    if cell.cell_type == 'code':
        print(f'Executing NB13 cell {cell_index+1}: '+cell.source.splitlines()[0],flush=True)


client.on_cell_start = log_cell
try:
    client.execute()
    print('NB13 executed successfully',flush=True)
finally:
    nbformat.write(notebook,path)
    if manager.has_kernel:
        manager.shutdown_kernel(now=True)
