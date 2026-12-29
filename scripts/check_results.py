"""Проверка артефактов и критериев приёмки без повторного обучения."""
import argparse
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
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument("labs",nargs="*",default=["lab1","lab2","lab3","lab4"])
args=parser.parse_args()
assert set(args.labs)<=set(["lab1","lab2","lab3","lab4"]), "Укажите lab1, lab2, lab3 или lab4"
def notebook_check(lab):
    nb=nbformat.read(root/lab/f"{lab}.ipynb",4)
    nbformat.validate(nb)
    cells=[c for c in nb.cells if c.cell_type=="code"]
    assert [c.execution_count for c in cells]==list(range(1,len(cells)+1))
    assert not any(o.output_type=="error" for c in cells for o in c.outputs)
    figures=sum("image/png" in o.get("data",{}) for c in cells for o in c.outputs)
    assert figures>=5
    return len(cells),figures

if any(lab in args.labs for lab in ["lab1","lab2"]):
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
for lab in [name for name in args.labs if name in ("lab1","lab2")]:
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
if "lab3" in args.labs:
    from sklearn.metrics import adjusted_rand_score
    folder=root/"lab3"
    metrics=json.loads((folder/"artifacts/metrics.json").read_text(encoding="utf-8"))
    digest=hashlib.sha256((folder/"data/wholesale-customers.zip").read_bytes()).hexdigest()
    assert digest==metrics["data_sha256"]=="647e6a61683ed23f48c7b04e1e2be78835eca8758b32267603fc42a1479dbfb8"
    with zipfile.ZipFile(folder/"data/wholesale-customers.zip") as z:
        source=pd.read_csv(z.open("Wholesale customers data.csv"))
    assignments=pd.read_csv(folder/"artifacts/cluster_assignments.csv")
    pd.testing.assert_frame_equal(assignments.drop(columns="cluster"),source)
    ari=adjusted_rand_score(assignments.Channel,assignments.cluster)
    sizes=assignments.cluster.value_counts().sort_index().tolist()
    grid=pd.read_csv(folder/"artifacts/kmeans_grid.csv")
    assert len(grid)==14 and set(grid.variant)=={"raw","log1p"}
    assert metrics["n_rows"]==len(source)==440 and metrics["random_state"]==42
    assert np.isclose(metrics["ari"],ari) and metrics["cluster_sizes"]==sizes
    assert metrics["min_cluster_size"]==min(sizes) and metrics["ari_threshold"]==.30
    assert metrics["min_cluster_threshold"]==20
    assert metrics["passed"]==(ari>=.30 and min(sizes)>=20)
    n,figs=notebook_check("lab3")
    all_passed &= metrics["passed"]
    print(f"lab3: {'PASS' if metrics['passed'] else 'FAIL'}, ARI={ari:.4f}, min cluster={min(sizes)}, code cells={n}, figures={figs}")

if "lab4" in args.labs:
    from sklearn.metrics import balanced_accuracy_score, log_loss
    folder=root/"lab4"
    metrics=json.loads((folder/"artifacts/metrics.json").read_text(encoding="utf-8"))
    digest=hashlib.sha256((folder/"data/cybersecurity-intrusion.zip").read_bytes()).hexdigest()
    assert digest==metrics["data_sha256"]=="01c9aa61d3002828fd11fae35ade5cefd2ad22fe00430f6771e04f91ef293673"
    with zipfile.ZipFile(folder/"data/cybersecurity-intrusion.zip") as z:
        source=pd.read_csv(z.open("cybersecurity_intrusion_data.csv"),keep_default_na=False)
    train,test=train_test_split(source,test_size=.20,random_state=42,stratify=source.attack_detected)
    preds=pd.read_csv(folder/"artifacts/test_predictions.csv")
    table=pd.read_csv(folder/"artifacts/test_metrics.csv").set_index("model")
    assert source.shape==(9537,11) and metrics["n_train"]==len(train)==7629 and metrics["n_test"]==len(test)==1908
    assert metrics["n_rows"]==9537 and metrics["n_variables"]==11 and metrics["random_state"]==42
    assert metrics["target"]=="attack_detected" and metrics["n_bins"]==3
    assert preds.row_index.tolist()==test.index.tolist()
    assert preds.actual.tolist()==test.attack_detected.tolist()
    for model,row in table.iterrows():
        p=preds[model+" P(1)"]
        assert p.between(0,1).all()
        ba=balanced_accuracy_score(preds.actual,p>=.5)
        loss=log_loss(preds.actual,np.column_stack([1-p,p]),labels=[0,1])
        assert np.isclose(row.balanced_accuracy,ba) and np.isclose(row.log_loss,loss)
    ba=table.loc["Expert BDeu","balanced_accuracy"]
    base=table.loc["Majority (prior)","balanced_accuracy"]
    loss=table.loc["Expert BDeu","log_loss"]
    assert np.isclose(ba,metrics["expert_balanced_accuracy"]) and np.isclose(base,metrics["majority_balanced_accuracy"])
    assert np.isclose(loss,metrics["expert_log_loss"])
    assert metrics["passed"]==(ba>base)
    zeros=pd.read_csv(folder/"artifacts/cpd_zeros.csv")
    assert zeros.BDeu_zero.sum()==0
    assert len(pd.read_csv(folder/"artifacts/probability_queries.csv"))==3
    n,figs=notebook_check("lab4")
    all_passed &= metrics["passed"]
    print(f"lab4: {'PASS' if metrics['passed'] else 'FAIL'}, BA={ba:.4f}, baseline={base:.4f}, log-loss={loss:.4f}, code cells={n}, figures={figs}")

sys.exit(0 if all_passed else 1)

