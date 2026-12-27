"""PyTorch implementations of the manuscript TabTransformer and selected ACAT."""
from __future__ import annotations
import copy, random
from pathlib import Path
import numpy as np, pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from sklearn.metrics import f1_score

NUM_COLS = [
    "Age","Daily_Usage_Hours","Sleep_Hours","Academic_Performance",
    "Social_Interactions","Exercise_Hours","Anxiety_Level","Depression_Level",
    "Self_Esteem","Parental_Control","Screen_Time_Before_Bed",
    "Phone_Checks_Per_Day","Apps_Used_Daily","Time_on_Social_Media",
    "Time_on_Gaming","Time_on_Education","Family_Communication","Weekend_Usage_Hours"
]
CAT_COLS = ["Gender","School_Grade","Phone_Usage_Purpose"]
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
CLASSES = ["Absence","Mild","Moderate","Severe"]

def seed_all(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic=True
    torch.backends.cudnn.benchmark=False

def fit_preprocessing(X_fit, X_apply):
    imp=SimpleImputer(strategy="median")
    scaler=StandardScaler()
    a=scaler.fit_transform(imp.fit_transform(X_fit[NUM_COLS]))
    b=scaler.transform(imp.transform(X_apply[NUM_COLS]))
    ac=[]; bc=[]; cards=[]
    for col in CAT_COLS:
        fit=X_fit[col].fillna("__MISSING__").astype(str)
        apply=X_apply[col].fillna("__MISSING__").astype(str)
        vals=sorted(fit.unique())
        mp={v:i+1 for i,v in enumerate(vals)}
        ac.append(fit.map(mp).fillna(0).astype(int).to_numpy())
        bc.append(apply.map(mp).fillna(0).astype(int).to_numpy())
        cards.append(len(mp)+1)
    return (a.astype("float32"),b.astype("float32"),
            np.column_stack(ac).astype("int64"),np.column_stack(bc).astype("int64"),cards)

class TabTransformer(nn.Module):
    # Architecture from original notebook: 8-d embeddings, 2 layers, 2 heads,
    # FF width 32, then 64/32 classifier with ReLU and dropout.
    def __init__(self, n_num, cards, n_classes=4):
        super().__init__()
        self.embeddings=nn.ModuleList([nn.Embedding(c,8) for c in cards])
        layer=nn.TransformerEncoderLayer(d_model=8,nhead=2,dim_feedforward=32,
                    dropout=0.1,batch_first=True,activation="gelu")
        self.transformer=nn.TransformerEncoder(layer,num_layers=2)
        self.classifier=nn.Sequential(
            nn.Linear(len(cards)*8+n_num,64),nn.ReLU(),nn.Dropout(0.2),
            nn.Linear(64,32),nn.ReLU(),nn.Dropout(0.1),nn.Linear(32,n_classes))
    def forward(self,xn,xc):
        z=torch.stack([emb(xc[:,i]) for i,emb in enumerate(self.embeddings)],dim=1)
        z=self.transformer(z).reshape(len(xn),-1)
        return self.classifier(torch.cat([xn,z],dim=1))

class ACAT(nn.Module):
    # Exact selected cell-164 structure.
    def __init__(self,n_num,cards,n_classes=4,d=32,heads=4,layers=2,dropout=.2):
        super().__init__()
        self.num_projection=nn.Linear(n_num,d)
        self.cat_embeddings=nn.ModuleList([nn.Embedding(c,d) for c in cards])
        self.feature_gate=nn.Sequential(nn.Linear(d,d),nn.ReLU(),nn.Linear(d,1))
        enc=nn.TransformerEncoderLayer(d_model=d,nhead=heads,dim_feedforward=64,
                dropout=dropout,batch_first=True,activation="gelu")
        self.transformer=nn.TransformerEncoder(enc,num_layers=layers)
        self.norm=nn.LayerNorm(d)
        self.classifier=nn.Sequential(nn.Linear(d*(len(cards)+1),64),nn.GELU(),
            nn.Dropout(dropout),nn.Linear(64,32),nn.GELU(),nn.Dropout(dropout),
            nn.Linear(32,n_classes))
    def forward(self,xn,xc):
        nt=self.num_projection(xn).unsqueeze(1)
        ct=torch.stack([emb(xc[:,i]) for i,emb in enumerate(self.cat_embeddings)],dim=1)
        tokens=torch.cat([nt,ct],dim=1)
        weights=torch.softmax(self.feature_gate(tokens),dim=1)
        z=self.norm(self.transformer(tokens*weights))
        return self.classifier(z.flatten(start_dim=1))

class ClassBalancedFocalLoss(nn.Module):
    def __init__(self,weights,gamma=2.):
        super().__init__()
        self.register_buffer("weights",torch.tensor(weights,dtype=torch.float32))
        self.gamma=gamma
    def forward(self,logits,y):
        lp=F.log_softmax(logits,dim=1)
        logpt=lp.gather(1,y[:,None]).squeeze(1)
        pt=logpt.exp()
        return (-self.weights[y]*(1-pt).pow(self.gamma)*logpt).mean()

def weights_for(y):
    present=np.unique(y)
    w=compute_class_weight(class_weight="balanced",classes=present,y=y)
    out=np.ones(4,dtype=np.float32)
    for c,v in zip(present,w): out[int(c)]=float(v)
    return out

def _loader(xn,xc,y=None,batch=128,shuffle=False):
    ts=[torch.tensor(xn,dtype=torch.float32),torch.tensor(xc,dtype=torch.long)]
    if y is not None: ts.append(torch.tensor(y,dtype=torch.long))
    return DataLoader(TensorDataset(*ts),batch_size=batch,shuffle=shuffle)

def _fit_epochs(model,train_loader,val_loader,criterion,epochs,patience,clip=None):
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=.0001)
    best=-1.; best_epoch=1; best_state=None; stale=0; history=[]
    for ep in range(epochs):
        model.train()
        for xn,xc,y in train_loader:
            xn,xc,y = xn.to(DEVICE),xc.to(DEVICE),y.to(DEVICE)
            opt.zero_grad(); loss=criterion(model(xn,xc),y); loss.backward()
            if clip: torch.nn.utils.clip_grad_norm_(model.parameters(),clip)
            opt.step()
        model.eval(); ys=[]; ps=[]
        with torch.no_grad():
            for xn,xc,y in val_loader:
                logits=model(xn.to(DEVICE),xc.to(DEVICE))
                ps.extend(logits.argmax(1).cpu().numpy()); ys.extend(y.numpy())
        score=f1_score(ys,ps,average="macro",zero_division=0)
        history.append({"epoch":ep+1,"validation_macro_f1":score})
        if score>best:
            best=score; best_epoch=ep+1; best_state=copy.deepcopy(model.state_dict()); stale=0
        else: stale+=1
        if stale>=patience: break
    if best_state is None: raise RuntimeError("No best model state produced.")
    model.load_state_dict(best_state)
    return model,best_epoch,best,pd.DataFrame(history)

def run_torch_experiment(X,y,assignments,name,outdir,architecture):
    """Run full 25-fold outer CV with inner-only preprocessing and full outer refit."""
    from sklearn.metrics import accuracy_score,f1_score,balanced_accuracy_score
    from reproducibility_common import LABEL_TO_ID
    rows=[]; metrics=[]
    pairs=[]
    for (rep,fold),g in assignments.groupby(["repeat","fold"],sort=True):
        te=g.sample_index.to_numpy(int); mask=np.ones(len(X),bool); mask[te]=False
        pairs.append((int(rep),int(fold),np.flatnonzero(mask),te))
    for rep,fold,tr,te in pairs:
        seed=42+(rep-1)*5+(fold-1); seed_all(seed)
        Xtr=X.iloc[tr].copy(); Xte=X.iloc[te].copy(); ytr=np.array([LABEL_TO_ID[v] for v in y[tr]])
        inner, val=train_test_split(np.arange(len(tr)),test_size=.15 if architecture=="tab" else .10,
                                    random_state=seed,stratify=ytr)
        a,b,ac,bc,cards=fit_preprocessing(Xtr.iloc[inner],Xtr.iloc[val])
        if architecture=="tab":
            model=TabTransformer(a.shape[1],cards).to(DEVICE)
            criterion=nn.CrossEntropyLoss(weight=torch.tensor(weights_for(ytr[inner]),dtype=torch.float32,device=DEVICE))
            epochs=50; clip=None
        else:
            model=ACAT(a.shape[1],cards).to(DEVICE)
            criterion=ClassBalancedFocalLoss(weights_for(ytr[inner]),gamma=2.).to(DEVICE)
            epochs=60; clip=1.
        train_loader=_loader(a,ac,ytr[inner],128,True)
        val_loader=_loader(b,bc,ytr[val],256,False)
        model,best_epoch,best_f1,history=_fit_epochs(model,train_loader,val_loader,criterion,epochs,8,clip)
        # Refit preprocessing on full outer training fold, then train fresh model
        full_num,test_num,full_cat,test_cat,full_cards=fit_preprocessing(Xtr,Xte)
        seed_all(seed)
        if architecture=="tab":
            final=TabTransformer(full_num.shape[1],full_cards).to(DEVICE)
            final_loss=nn.CrossEntropyLoss(weight=torch.tensor(weights_for(ytr),dtype=torch.float32,device=DEVICE))
        else:
            final=ACAT(full_num.shape[1],full_cards).to(DEVICE)
            final_loss=ClassBalancedFocalLoss(weights_for(ytr),gamma=2.).to(DEVICE)
        full_loader=_loader(full_num,full_cat,ytr,128,True)
        opt=torch.optim.AdamW(final.parameters(),lr=.001,weight_decay=.0001)
        for ep in range(best_epoch):
            final.train()
            for xn,xc,yy in full_loader:
                xn,xc,yy=xn.to(DEVICE),xc.to(DEVICE),yy.to(DEVICE)
                opt.zero_grad(); loss=final_loss(final(xn,xc),yy); loss.backward()
                if architecture=="acat": torch.nn.utils.clip_grad_norm_(final.parameters(),1.)
                opt.step()
        final.eval()
        with torch.no_grad():
            yp=final(torch.tensor(test_num,dtype=torch.float32,device=DEVICE),
                     torch.tensor(test_cat,dtype=torch.long,device=DEVICE)).argmax(1).cpu().numpy()
        yt=np.array([LABEL_TO_ID[v] for v in y[te]])
        metrics.append({"model":name,"repeat":rep,"fold":fold,
            "accuracy":accuracy_score(yt,yp),"macro_f1":f1_score(yt,yp,average="macro",zero_division=0),
            "balanced_accuracy":balanced_accuracy_score(yt,yp),"best_epoch":best_epoch,
            "validation_macro_f1":best_f1})
        rows.extend([{"model":name,"repeat":rep,"fold":fold,"sample_index":int(i),
                      "y_true":int(t),"y_pred":int(p)} for i,t,p in zip(te,yt,yp)])
        print(f"{name}: repeat {rep}, fold {fold}/5 complete; best epoch={best_epoch}")
    pred=pd.DataFrame(rows).sort_values(["repeat","fold","sample_index"]).reset_index(drop=True)
    fm=pd.DataFrame(metrics)
    if len(pred)!=15000 or len(fm)!=25: raise AssertionError("Incomplete 25-fold experiment.")
    pred.to_csv(Path(outdir)/f"{name}_predictions.csv",index=False)
    fm.to_csv(Path(outdir)/f"{name}_fold_metrics.csv",index=False)
    return pred,fm
