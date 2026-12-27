"""
Shared, auditable experiment utilities.
All model notebooks are independent entry points and call this module.
"""
from __future__ import annotations
import os, json, random, platform, warnings
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedStratifiedKFold, train_test_split
from sklearn.metrics import (accuracy_score, f1_score, balanced_accuracy_score,
                             classification_report, confusion_matrix)
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, ExtraTreesClassifier, StackingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.base import clone

SEED = 42
CLASSES = ["Absence", "Mild", "Moderate", "Severe"]
LABEL_TO_ID = {v:i for i,v in enumerate(CLASSES)}
ID_TO_LABEL = {i:v for v,i in LABEL_TO_ID.items()}
CAT_COLS = ["Gender", "School_Grade", "Phone_Usage_Purpose"]
NUM_COLS = [
    "Age", "Daily_Usage_Hours", "Sleep_Hours", "Academic_Performance",
    "Social_Interactions", "Exercise_Hours", "Anxiety_Level", "Depression_Level",
    "Self_Esteem", "Parental_Control", "Screen_Time_Before_Bed",
    "Phone_Checks_Per_Day", "Apps_Used_Daily", "Time_on_Social_Media",
    "Time_on_Gaming", "Time_on_Education", "Family_Communication",
    "Weekend_Usage_Hours"
]

def seed_everything(seed=SEED):
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed); np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    except ImportError:
        pass

def load_dataset(path):
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Required raw dataset not found: {path}. Place the original "
            "teen_phone_addiction_dataset.csv at data/teen_phone_addiction_dataset.csv. "
            "No model training or reproduction can run without it."
        )
    df = pd.read_csv(path)
    required = set(NUM_COLS + CAT_COLS + ["Addiction_Level"])
    missing = sorted(required - set(df.columns))
    if missing: raise ValueError(f"Dataset is missing required columns: {missing}")
    if len(df) != 3000: raise ValueError(f"Expected 3,000 rows; found {len(df)}.")
    if df[NUM_COLS + ["Addiction_Level"]].select_dtypes(exclude=[np.number]).shape[1]:
        raise TypeError("Expected numerical values in numerical columns and Addiction_Level.")
    # pd.cut bins reproduce the manuscript's four operational intervals.
    y = pd.cut(df["Addiction_Level"], bins=[0,4,6,8,10],
               labels=CLASSES, include_lowest=True, right=True)
    if y.isna().any():
        bad = int(y.isna().sum())
        raise ValueError(f"{bad} Addiction_Level values fall outside [0,10] or are missing.")
    X = df[NUM_COLS + CAT_COLS].copy()
    if X.shape[1] != 21: raise AssertionError(f"Expected 21 predictors, got {X.shape[1]}")
    if y.value_counts().to_dict() != {"Severe":2248,"Moderate":517,"Mild":193,"Absence":42}:
        warnings.warn("Target counts differ from manuscript Table 1; record discrepancy in audit.")
    return X, y.astype(str).to_numpy(), df

def make_or_load_folds(X, y, path):
    path = Path(path)
    if path.exists():
        a = pd.read_csv(path)
        required = {"repeat","fold","sample_index","y_true"}
        if not required.issubset(a.columns): raise ValueError(f"Fold file missing {required-set(a.columns)}")
        if len(a) != 15000: raise ValueError(f"Expected 15,000 held-out assignments; found {len(a)}")
        if a.duplicated(["repeat","sample_index"]).any(): raise ValueError("Duplicate sample in a repeat.")
        for _, r in a.iterrows():
            if int(r.sample_index) >= len(y) or int(r.y_true) != LABEL_TO_ID[y[int(r.sample_index)]]:
                raise ValueError("Fold assignment true labels do not match the current dataset.")
        return a
    cv = RepeatedStratifiedKFold(n_splits=5, n_repeats=5, random_state=SEED)
    rows=[]
    for fold_id,(tr,te) in enumerate(cv.split(X,y), start=1):
        rep=(fold_id-1)//5+1; fold=(fold_id-1)%5+1
        for idx in te:
            rows.append({"repeat":rep,"fold":fold,"sample_index":int(idx),
                         "y_true":LABEL_TO_ID[y[idx]]})
    a=pd.DataFrame(rows).sort_values(["repeat","fold","sample_index"]).reset_index(drop=True)
    assert len(a)==15000 and not a.duplicated(["repeat","sample_index"]).any()
    path.parent.mkdir(parents=True,exist_ok=True); a.to_csv(path,index=False)
    return a

def fold_pairs(assignments, n):
    pairs=[]
    for (rep,fold),g in assignments.groupby(["repeat","fold"],sort=True):
        te=g.sample_index.to_numpy(dtype=int)
        mask=np.ones(n,dtype=bool); mask[te]=False
        tr=np.flatnonzero(mask)
        if len(tr)!=2400 or len(te)!=600: raise AssertionError("Outer split is not 2,400/600.")
        pairs.append((int(rep),int(fold),tr,te))
    if len(pairs)!=25: raise AssertionError(f"Expected 25 folds; found {len(pairs)}")
    return pairs

def svm_estimator():
    numeric=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())])
    ordinal=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
        ("encode",OrdinalEncoder(categories=[["7th","8th","9th","10th","11th","12th"]],
                                 handle_unknown="use_encoded_value",unknown_value=-1))])
    nominal=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                      ("onehot",OneHotEncoder(handle_unknown="ignore"))])
    prep=ColumnTransformer([("num",numeric,NUM_COLS),("grade",ordinal,["School_Grade"]),
                            ("nominal",nominal,["Gender","Phone_Usage_Purpose"])])
    return Pipeline([("preprocessing",prep),("classifier",SVC(C=1.0,kernel="rbf",
        gamma="scale",class_weight="balanced",probability=True,random_state=SEED))])

def cafo_estimator():
    numeric=Pipeline([("imputer",SimpleImputer(strategy="median")),("scale",StandardScaler())])
    categorical=Pipeline([("imputer",SimpleImputer(strategy="most_frequent")),
                          ("onehot",OneHotEncoder(handle_unknown="ignore"))])
    prep=ColumnTransformer([("num",numeric,NUM_COLS),("cat",categorical,CAT_COLS)])
    def base(est):
        return Pipeline([("preprocessing",clone(prep)),("classifier",est)])
    svm=base(SVC(C=1.0,kernel="rbf",gamma="scale",class_weight="balanced",
                 probability=True,random_state=SEED))
    rf=base(RandomForestClassifier(n_estimators=400,min_samples_leaf=2,
        random_state=SEED,n_jobs=1))
    et=base(ExtraTreesClassifier(n_estimators=400,min_samples_leaf=2,
        random_state=SEED,n_jobs=1))
    return StackingClassifier(estimators=[("svm",svm),("rf",rf),("extra_trees",et)],
        final_estimator=LogisticRegression(max_iter=3000,class_weight="balanced"),
        stack_method="predict_proba",cv=5,passthrough=False,n_jobs=1)

def summarize_predictions(pred, model_name, outdir):
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
    fold_rows=[]
    for (rep,fold),g in pred.groupby(["repeat","fold"],sort=True):
        yt=g.y_true.to_numpy(); yp=g.y_pred.to_numpy()
        fold_rows.append({"model":model_name,"repeat":rep,"fold":fold,
            "accuracy":accuracy_score(yt,yp),"macro_f1":f1_score(yt,yp,average="macro",zero_division=0),
            "balanced_accuracy":balanced_accuracy_score(yt,yp)})
    fr=pd.DataFrame(fold_rows)
    fr.to_csv(out/f"{model_name}_fold_metrics.csv",index=False)
    summary=fr[["accuracy","macro_f1","balanced_accuracy"]].agg(["mean","std"]).T
    summary.to_csv(out/f"{model_name}_summary.csv")
    labels=[0,1,2,3]
    rep=classification_report(pred.y_true,pred.y_pred,labels=labels,
        target_names=CLASSES,output_dict=True,zero_division=0)
    pd.DataFrame(rep).T.to_csv(out/f"{model_name}_pooled_classification_report.csv")
    cm=confusion_matrix(pred.y_true,pred.y_pred,labels=labels)
    pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(out/f"{model_name}_confusion_matrix.csv")
    return fr, summary, rep, cm

def save_predictions(rows, model_name, outdir):
    pred=pd.DataFrame(rows).sort_values(["repeat","fold","sample_index"]).reset_index(drop=True)
    if len(pred)!=15000: raise AssertionError(f"{model_name}: expected 15,000 predictions, got {len(pred)}")
    if pred.duplicated(["repeat","sample_index"]).any(): raise AssertionError("Duplicate held-out sample/repeat.")
    pred.to_csv(Path(outdir)/f"{model_name}_predictions.csv",index=False)
    return pred

def run_torch_experiment(X, y, assignments, model_name, outdir, architecture):
    """Leakage-controlled outer CV for TabTransformer (architecture='tab') or ACAT."""
    import torch
    from torch import nn
    from torch.utils.data import TensorDataset, DataLoader
    from sklearn.model_selection import train_test_split
    from sklearn.preprocessing import StandardScaler
    from sklearn.impute import SimpleImputer
    from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score
    from collections import Counter
    device=torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows=[]; fold_metrics=[]
    cat_cols=CAT_COLS
    num_cols=NUM_COLS
    class_ids=np.array([LABEL_TO_ID[v] for v in y],dtype=np.int64)
    for rep,fold,tr_idx,te_idx in fold_pairs(assignments,len(X)):
        seed_everything(SEED + (rep-1)*5 + fold)
        # deterministic inner validation split; outer test is never touched
        inner_tr, val_idx=train_test_split(tr_idx,test_size=0.15 if architecture=="tab" else 0.10,
            random_state=SEED+(rep-1)*5+fold,stratify=class_ids[tr_idx])
        # Fit preprocessing only on inner training records (leakage-safe)
        imp=SimpleImputer(strategy="median")
        scaler=StandardScaler()
        xnum_inner=scaler.fit_transform(imp.fit_transform(X.iloc[inner_tr][num_cols]))
        xnum_val=scaler.transform(imp.transform(X.iloc[val_idx][num_cols]))
        cats_inner=[]; cats_val=[]; vocab_sizes=[]
        for c in cat_cols:
            vals=X.iloc[inner_tr][c].fillna("__MISSING__").astype(str)
            vocab={v:i+1 for i,v in enumerate(sorted(vals.unique()))}
            def encode(s): return s.fillna("__MISSING__").astype(str).map(vocab).fillna(0).astype(int).to_numpy()
            cats_inner.append(encode(X.iloc[inner_tr][c])); cats_val.append(encode(X.iloc[val_idx][c]))
            vocab_sizes.append(len(vocab)+1)
        xcat_inner=np.stack(cats_inner,axis=1); xcat_val=np.stack(cats_val,axis=1)
        n_classes=4; d=8 if architecture=="tab" else 32
        class InnerModel(nn.Module):
            def __init__(self):
                super().__init__()
                self.emb=nn.ModuleList([nn.Embedding(v,d) for v in vocab_sizes])
                if architecture=="tab":
                    layer=nn.TransformerEncoderLayer(d_model=d,nhead=2,dim_feedforward=32,
                        dropout=0.1,batch_first=True,activation="gelu")
                    self.encoder=nn.TransformerEncoder(layer,num_layers=2)
                    self.head=nn.Sequential(nn.Linear(3*d+18,64),nn.ReLU(),nn.Dropout(.2),
                        nn.Linear(64,32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,4))
                else:
                    self.num_proj=nn.Linear(18,d)
                    self.gate=nn.Sequential(nn.Linear(d,d),nn.ReLU(),nn.Linear(d,1))
                    layer=nn.TransformerEncoderLayer(d_model=d,nhead=4,dim_feedforward=64,
                        dropout=.2,batch_first=True,activation="gelu")
                    self.encoder=nn.TransformerEncoder(layer,num_layers=2)
                    self.norm=nn.LayerNorm(d)
                    self.head=nn.Sequential(nn.Linear(4*d,64),nn.GELU(),nn.Dropout(.2),
                        nn.Linear(64,32),nn.GELU(),nn.Dropout(.2),nn.Linear(32,4))
            def forward(self,xn,xc):
                toks=torch.stack([e(xc[:,i]) for i,e in enumerate(self.emb)],dim=1)
                if architecture=="tab":
                    z=self.encoder(toks).flatten(1)
                    return self.head(torch.cat([z,xn],dim=1))
                nt=self.num_proj(xn).unsqueeze(1)
                tokens=torch.cat([nt,toks],dim=1)
                weights=torch.softmax(self.gate(tokens),dim=1)
                tokens=tokens*weights
                z=self.norm(self.encoder(tokens))
                return self.head(z.flatten(1))
        model=InnerModel().to(device)
        # Inner training weights only; focal loss for ACAT.
        counts=np.bincount(class_ids[inner_tr],minlength=4)
        weights=torch.tensor(len(inner_tr)/(4*np.maximum(counts,1)),dtype=torch.float32,device=device)
        if architecture=="tab":
            criterion=nn.CrossEntropyLoss(weight=weights)
        else:
            class FocalLoss(nn.Module):
                def __init__(self,alpha,gamma=2): super().__init__(); self.alpha=alpha; self.gamma=gamma
                def forward(self,logits,target):
                    logp=torch.log_softmax(logits,dim=1); p=logp.exp()
                    idx=torch.arange(len(target),device=target.device)
                    return (-self.alpha[target]*(1-p[idx,target]).pow(self.gamma)*logp[idx,target]).mean()
            criterion=FocalLoss(weights,2)
        opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
        ds=TensorDataset(torch.tensor(xnum_inner,dtype=torch.float32),
            torch.tensor(xcat_inner,dtype=torch.long),torch.tensor(class_ids[inner_tr],dtype=torch.long))
        loader=DataLoader(ds,batch_size=128,shuffle=True)
        xv=torch.tensor(xnum_val,dtype=torch.float32,device=device)
        cv=torch.tensor(xcat_val,dtype=torch.long,device=device)
        yv=class_ids[val_idx]
        best=-1; best_epoch=1; patience=0; max_epochs=50 if architecture=="tab" else 60
        best_state=None
        for epoch in range(max_epochs):
            model.train()
            for bn,bc,by in loader:
                bn,bc,by=bn.to(device),bc.to(device),by.to(device)
                opt.zero_grad(); loss=criterion(model(bn,bc),by); loss.backward()
                if architecture!="tab": torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
                opt.step()
            model.eval()
            with torch.no_grad():
                vp=model(xv,cv).argmax(1).cpu().numpy()
            score=f1_score(yv,vp,average="macro",zero_division=0)
            if score>best:
                best=score; best_epoch=epoch+1; patience=0
                best_state={k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            else:
                patience+=1
                if patience>=8: break
        # Refit preprocessing and vocab on complete outer training fold.
        imp2=SimpleImputer(strategy="median"); scaler2=StandardScaler()
        xtr=scaler2.fit_transform(imp2.fit_transform(X.iloc[tr_idx][num_cols]))
        xte=scaler2.transform(imp2.transform(X.iloc[te_idx][num_cols]))
        cats_tr=[]; cats_te=[]; vocab_sizes2=[]
        for c in cat_cols:
            vals=X.iloc[tr_idx][c].fillna("__MISSING__").astype(str)
            vocab={v:i+1 for i,v in enumerate(sorted(vals.unique()))}
            def enc(s): return s.fillna("__MISSING__").astype(str).map(vocab).fillna(0).astype(int).to_numpy()
            cats_tr.append(enc(X.iloc[tr_idx][c])); cats_te.append(enc(X.iloc[te_idx][c]))
            vocab_sizes2.append(len(vocab)+1)
        xct=np.stack(cats_tr,axis=1); xce=np.stack(cats_te,axis=1)
        # Recreate model because full-fold vocabulary sizes may differ.
        class FinalModel(nn.Module):
            def __init__(self):
                super().__init__(); self.emb=nn.ModuleList([nn.Embedding(v,d) for v in vocab_sizes2])
                if architecture=="tab":
                    self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=d,nhead=2,
                        dim_feedforward=32,dropout=.1,batch_first=True,activation="gelu"),num_layers=2)
                    self.head=nn.Sequential(nn.Linear(3*d+18,64),nn.ReLU(),nn.Dropout(.2),
                        nn.Linear(64,32),nn.ReLU(),nn.Dropout(.1),nn.Linear(32,4))
                else:
                    self.num_proj=nn.Linear(18,d)
                    self.gate=nn.Sequential(nn.Linear(d,d),nn.ReLU(),nn.Linear(d,1))
                    self.encoder=nn.TransformerEncoder(nn.TransformerEncoderLayer(d_model=d,nhead=4,
                        dim_feedforward=64,dropout=.2,batch_first=True,activation="gelu"),num_layers=2)
                    self.norm=nn.LayerNorm(d)
                    self.head=nn.Sequential(nn.Linear(4*d,64),nn.GELU(),nn.Dropout(.2),
                        nn.Linear(64,32),nn.GELU(),nn.Dropout(.2),nn.Linear(32,4))
            def forward(self,xn,xc):
                toks=torch.stack([e(xc[:,i]) for i,e in enumerate(self.emb)],dim=1)
                if architecture=="tab": return self.head(torch.cat([self.encoder(toks).flatten(1),xn],1))
                tokens=torch.cat([self.num_proj(xn).unsqueeze(1),toks],1)
                tokens=tokens*torch.softmax(self.gate(tokens),dim=1)
                return self.head(self.norm(self.encoder(tokens)).flatten(1))
        final=FinalModel().to(device)
        # Train final model for selected epoch count on all outer-training records.
        cnt=np.bincount(class_ids[tr_idx],minlength=4)
        w=torch.tensor(len(tr_idx)/(4*np.maximum(cnt,1)),dtype=torch.float32,device=device)
        if architecture=="tab": crit=nn.CrossEntropyLoss(weight=w)
        else:
            class FL(nn.Module):
                def forward(self,logits,target):
                    lp=torch.log_softmax(logits,1); pp=lp.exp(); ii=torch.arange(len(target),device=target.device)
                    return (-w[target]*(1-pp[ii,target]).pow(2)*lp[ii,target]).mean()
            crit=FL()
        optimizer=torch.optim.AdamW(final.parameters(),lr=.001,weight_decay=.0001)
        full_ds=TensorDataset(torch.tensor(xtr,dtype=torch.float32),
            torch.tensor(xct,dtype=torch.long),torch.tensor(class_ids[tr_idx],dtype=torch.long))
        full_loader=DataLoader(full_ds,batch_size=128,shuffle=True)
        for epoch in range(best_epoch):
            final.train()
            for bn,bc,by in full_loader:
                bn,bc,by=bn.to(device),bc.to(device),by.to(device)
                optimizer.zero_grad(); loss=crit(final(bn,bc),by); loss.backward()
                if architecture!="tab": torch.nn.utils.clip_grad_norm_(final.parameters(),1.0)
                optimizer.step()
        final.eval()
        with torch.no_grad():
            yp=final(torch.tensor(xte,dtype=torch.float32,device=device),
                     torch.tensor(xce,dtype=torch.long,device=device)).argmax(1).cpu().numpy()
        yt=class_ids[te_idx]
        fold_metrics.append({"model":model_name,"repeat":rep,"fold":fold,
            "accuracy":accuracy_score(yt,yp),"macro_f1":f1_score(yt,yp,average="macro",zero_division=0),
            "balanced_accuracy":balanced_accuracy_score(yt,yp),"best_epoch":best_epoch,
            "validation_macro_f1":best})
        rows.extend([{"model":model_name,"repeat":rep,"fold":fold,"sample_index":int(i),
                      "y_true":int(t),"y_pred":int(p)} for i,t,p in zip(te_idx,yt,yp)])
        print(f"{model_name}: repeat {rep}, fold {fold}/5 complete; best epoch={best_epoch}")
    out=Path(outdir); out.mkdir(parents=True,exist_ok=True)
    pred=pd.DataFrame(rows).sort_values(["repeat","fold","sample_index"])
    pred.to_csv(out/f"{model_name}_predictions.csv",index=False)
    fm=pd.DataFrame(fold_metrics)
    fm.to_csv(out/f"{model_name}_fold_metrics.csv",index=False)
    fm[["accuracy","macro_f1","balanced_accuracy"]].agg(["mean","std"]).to_csv(out/f"{model_name}_summary.csv")
    report=classification_report(pred.y_true,pred.y_pred,labels=[0,1,2,3],
        target_names=CLASSES,output_dict=True,zero_division=0)
    pd.DataFrame(report).T.to_csv(out/f"{model_name}_pooled_classification_report.csv")
    cm=confusion_matrix(pred.y_true,pred.y_pred,labels=[0,1,2,3])
    pd.DataFrame(cm,index=CLASSES,columns=CLASSES).to_csv(out/f"{model_name}_confusion_matrix.csv")
    return pred, fm
