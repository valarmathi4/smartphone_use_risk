from pathlib import Path
from itertools import combinations
import numpy as np, pandas as pd
from scipy.stats import t
from statsmodels.stats.multitest import multipletests
from sklearn.metrics import classification_report, confusion_matrix, precision_recall_fscore_support
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"results"; OUT.mkdir(exist_ok=True)
MODELS=["SVM","TabTransformer","ACAT","CAFO-HL"]
CLASSES=["Absence","Mild","Moderate","Severe"]
preds={m:pd.read_csv(OUT/f"{m}_predictions.csv") for m in MODELS}
key=["repeat","fold","sample_index","y_true"]
ref=preds[MODELS[0]][key].sort_values(key).reset_index(drop=True)
for m,p in preds.items():
    q=p[key].sort_values(key).reset_index(drop=True)
    if len(p)!=15000 or not q.equals(ref): raise ValueError(f"{m} prediction keys/labels not aligned")
    if p.duplicated(["repeat","sample_index"]).any(): raise ValueError(f"{m} duplicate record within repeat")
    if not p.y_pred.isin([0,1,2,3]).all(): raise ValueError(f"{m} invalid prediction label")
allfold=[]
for m in MODELS:
    p=preds[m]
    for (r,f),g in p.groupby(["repeat","fold"],sort=True):
        yt=g.y_true.to_numpy(); yp=g.y_pred.to_numpy()
        from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score
        allfold.append({"model":m,"repeat":r,"fold":f,
            "accuracy":accuracy_score(yt,yp),"macro_f1":f1_score(yt,yp,average="macro",zero_division=0),
            "balanced_accuracy":balanced_accuracy_score(yt,yp)})
fm=pd.DataFrame(allfold); fm.to_csv(OUT/"All_Model_Fold_Metrics.csv",index=False)
summary=fm.groupby("model")[["accuracy","macro_f1","balanced_accuracy"]].agg(["mean","std"])
summary.to_csv(ROOT/"Combined_Model_Results.csv")
tests=[]
for a,b in combinations(MODELS,2):
    aa=fm[fm.model==a].sort_values(["repeat","fold"])
    bb=fm[fm.model==b].sort_values(["repeat","fold"])
    for metric in ["accuracy","macro_f1","balanced_accuracy"]:
        d=aa[metric].to_numpy()-bb[metric].to_numpy()
        md=d.mean(); var=d.var(ddof=1); corr=1/25+.25
        if var==0: tv=0. if md==0 else np.sign(md)*np.inf; pv=1. if md==0 else 0.
        else: tv=md/np.sqrt(corr*var); pv=2*t.sf(abs(tv),24)
        tests.append({"comparison":f"{a} - {b}","metric":metric,"mean_difference_pp":md*100,
                      "t_statistic":tv,"raw_p":pv})
td=pd.DataFrame(tests); td["holm_p"]=multipletests(td.raw_p,method="holm")[1]
td.to_csv(OUT/"Corrected_Resampled_Tests_Holm.csv",index=False)
for m,p in preds.items():
    rep=classification_report(p.y_true,p.y_pred,labels=[0,1,2,3],target_names=CLASSES,output_dict=True,zero_division=0)
    pd.DataFrame(rep).T.to_csv(OUT/f"{m}_pooled_classification_report.csv")
    cm=confusion_matrix(p.y_true,p.y_pred,labels=[0,1,2,3])
    pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(OUT/f"{m}_confusion_matrix.csv")
print("Aligned predictions: 4 × 15,000")
print(summary)
print(td)
