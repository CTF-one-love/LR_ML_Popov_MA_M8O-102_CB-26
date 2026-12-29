"""Альтернативный runner без ZeroMQ: выполняет ячейки и сохраняет stdout, таблицы и рисунки.

Используйте run_notebooks.py для стандартной проверки через Jupyter kernel.
"""
import base64
import io
import os
import sys
import traceback
from pathlib import Path
# Ограничиваем численные библиотеки до их импорта.
for variable in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS'):
    os.environ[variable] = '1'
import nbformat
from IPython.core.interactiveshell import InteractiveShell
from IPython.utils.capture import capture_output
from IPython.display import display, Image
from joblib import parallel_backend
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[1]
lab = sys.argv[1]
path = root/lab/f"{lab}.ipynb"
os.chdir(path.parent)
n = nbformat.read(path,as_version=4)
shell = InteractiveShell.instance()
def show(*args, **kwargs):
    for num in plt.get_fignums():
        buf=io.BytesIO()
        plt.figure(num).savefig(buf,format="png",dpi=110,bbox_inches="tight")
        display(Image(data=buf.getvalue()))
plt.show = show
i=0
for cell in n.cells:
    if cell.cell_type!="code": continue
    i+=1
    print(f"{lab} cell {i}: {cell.source.splitlines()[0][:80]}",flush=True)
    with capture_output(stdout=True,stderr=True,display=True) as captured, parallel_backend("threading", n_jobs=4):
        result=shell.run_cell(cell.source,store_history=True)
    if not result.success:
        print(captured.stdout, captured.stderr,file=sys.stderr)
        for out in captured.outputs:
            print(out.data.get("text/plain",""),file=sys.stderr)
        raise RuntimeError(f"Failed {lab} cell {i}") from (result.error_in_exec or result.error_before_exec)
    outputs=[]
    if captured.stdout:
        outputs.append(nbformat.v4.new_output("stream",name="stdout",text=captured.stdout))
        print(captured.stdout[:2000],flush=True)
    if captured.stderr:
        outputs.append(nbformat.v4.new_output("stream",name="stderr",text=captured.stderr))
    for rich in captured.outputs:
        outputs.append(nbformat.v4.new_output("display_data",data=rich.data,metadata=rich.metadata or {}))
    cell.outputs=outputs
    cell.execution_count=i
    nbformat.write(n,path)
nbformat.validate(n)
n.metadata["execution_method"]="Sequential IPython via run_cells.py; no ZeroMQ kernel in restricted environment"
nbformat.write(n,path)
print(f"Completed {lab}: {i} cells",flush=True)
