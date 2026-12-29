"""Запуск ноутбуков с чистого ядра и сохранение фактических выводов."""
import argparse
from pathlib import Path
import nbformat
from nbclient import NotebookClient

ROOT = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("labs", nargs="*", default=["lab1", "lab2", "lab3", "lab4"])
args = parser.parse_args()
for lab in args.labs:
    path = ROOT / lab / f"{lab}.ipynb"
    print(f"Executing {path.relative_to(ROOT)}", flush=True)
    notebook = nbformat.read(path, as_version=4)
    client = NotebookClient(notebook, timeout=1200, kernel_name="python3",
                            resources={"metadata":{"path":str(path.parent)}})
    client.execute()
    notebook.metadata['execution_method'] = 'Standard Jupyter kernel via nbclient'
    nbformat.validate(notebook)
    nbformat.write(notebook, path)
    print(f"Completed {lab}", flush=True)
