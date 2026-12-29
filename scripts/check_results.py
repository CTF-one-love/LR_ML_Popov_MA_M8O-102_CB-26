"""Проверка артефактов и критериев приёмки без повторного обучения."""
import hashlib
import json
from pathlib import Path
import sys
import zipfile
import nbformat
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split

root = Path(__file__).resolve().parents[1]
archive = root/"data"/"wine-quality.zip"
digest = hashlib.sha256(archive.read_bytes()).hexdigest()
assert digest == "3ed56667f4b828242bd732d7d1dd7f2861e54432239d7fa63877014cbb0304d4"
with zipfile.ZipFile(archive) as z:
    red = pd.read_csv(z.open("winequality-red.csv"),sep=";").assign(is_red=1)
    white = pd.read_csv(z.open("winequality-white.csv"),sep=";").assign(is_red=0)
raw = pd.concat([red,white],ignore_index=True)
wine = raw.drop_duplicates()
assert len(raw)==6497 and len(wine)==5320
assert not wine.isna().any().any()
all_passed=True
for lab in ["lab1","lab2"]:
    folder=root/lab
    metrics=json.loads((folder/"artifacts"/"metrics.json").read_text(encoding="utf-8"))
    data = pd.read_csv(folder/"artifacts"/"test_metrics.csv")
    notebook = nbformat.read(folder/f"{lab}.ipynb",4)
    nbformat.validate(notebook)
    code=[c for c in notebook.cells if c.cell_type=="code"]
    assert [c.execution_count for c in code]==list(range(1,len(code)+1))
    assert not any(o.output_type=="error" for c in code for o in c.outputs)
    assert metrics["data_sha256"]==digest and metrics["random_state"]==42
    assert metrics["n_train"]==4256 and metrics["n_test"]==1064
    if lab=="lab1":
        v,reference,threshold=metrics["test_r2"],data.iloc[1].R2,.4
        assert np.isclose(metrics["test_mae"],data.iloc[1].MAE)
    else:
        v,reference,threshold=metrics["test_f1"],data.iloc[2].F1,.55
        assert np.isclose(metrics["test_pr_auc_ap"],data.iloc[2]["PR-AUC (AP)"])
        assert metrics["stratify"]=="premium"
    assert np.isclose(v,reference) and metrics["threshold"]==threshold
    assert metrics["passed"] == (v>=threshold)
    all_passed &= metrics["passed"]
    n_figures=sum("image/png" in o.get("data",{}) for c in code for o in c.outputs)
    assert n_figures>=5
    print(f"{lab}: {'PASS' if metrics['passed'] else 'FAIL'}, value={v:.4f}, threshold={threshold:.2f}, code cells={len(code)}, figures={n_figures}")
sys.exit(0 if all_passed else 1)
