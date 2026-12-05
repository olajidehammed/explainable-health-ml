"""Synthetic appointment prediction: no actual patient data or clinical use."""
import math
import numpy as np
import pandas as pd
from scipy.special import expit, logit
from sklearn.model_selection import train_test_split, StratifiedKFold, GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score, brier_score_loss, log_loss, confusion_matrix

FEATURES=['age','travel_minutes','lead_days','prior_missed','reminder','access_barrier']
SEED=20261205
THRESHOLD=.30

def generate(n=2400,seed=SEED):
    if n<100: raise ValueError('Use at least 100 synthetic records')
    r=np.random.default_rng(seed)
    age=r.integers(18,81,n); barrier=r.binomial(1,.32,n)
    travel=np.clip(r.gamma(3,9,n)+barrier*15,1,150).round(1)
    lead=r.integers(1,61,n); prior=r.poisson(.9+barrier*.6,n).clip(0,8); reminder=r.binomial(1,.65,n)
    p=expit(-2.0+.018*(travel-30)+.025*(lead-25)+.48*prior-.65*reminder+.65*barrier-.012*(age-45)+.65*((lead>35)&(prior>=2)))
    y=r.binomial(1,p)
    x=pd.DataFrame(dict(age=age,travel_minutes=travel,lead_days=lead,prior_missed=prior,reminder=reminder,access_barrier=barrier),dtype=float)
    for k in ['travel_minutes','lead_days','prior_missed']:
        x.loc[r.random(n)<.04,k]=np.nan
    return x,y

def split(y,seed=SEED):
    ids=np.arange(len(y)); fit,rest=train_test_split(ids,test_size=.4,stratify=y,random_state=seed)
    cal,test=train_test_split(rest,test_size=.5,stratify=y[rest],random_state=seed+1)
    return fit,cal,test

def candidates(seed=SEED):
    return {'Logistic regression':(Pipeline([('impute',SimpleImputer(strategy='median')),('scale',StandardScaler()),('model',LogisticRegression(max_iter=1000,random_state=seed))]),{'model__C':[.1,1,10]}),
            'Random forest':(Pipeline([('impute',SimpleImputer(strategy='median')),('model',RandomForestClassifier(n_estimators=80,random_state=seed,n_jobs=1))]),{'model__max_depth':[4,8,None],'model__min_samples_leaf':[5,15]})}

def train(x,y,fit,cal,seed=SEED):
    if np.intersect1d(fit,cal).size: raise ValueError('Overlapping training and calibration sets')
    cv=StratifiedKFold(4,shuffle=True,random_state=seed); results={}; models={}
    for name,(pipe,grid) in candidates(seed).items():
        search=GridSearchCV(pipe,grid,cv=cv,scoring='roc_auc',n_jobs=1,error_score='raise').fit(x.iloc[fit],y[fit])
        models[name]=search.best_estimator_; results[name]={'cv_auc':float(search.best_score_),'params':search.best_params_}
    selected=max(results,key=lambda n:results[n]['cv_auc']); model=models[selected]
    # Fit a separate sigmoid calibrator using only the calibration partition.
    calibrator=LogisticRegression(C=1e4,max_iter=1000).fit(log_odds(model.predict_proba(x.iloc[cal])[:,1]),y[cal])
    return models,results,selected,calibrator

def log_odds(p): return logit(np.clip(p,1e-6,1-1e-6)).reshape(-1,1)

def calibrated(model,calibrator,x): return calibrator.predict_proba(log_odds(model.predict_proba(x)[:,1]))[:,1]

def metrics(y,p,threshold=THRESHOLD):
    y=np.asarray(y);p=np.asarray(p)
    if not len(y) or len(y)!=len(p) or not np.isfinite(p).all() or np.any((p<0)|(p>1)) or not np.isin(y,[0,1]).all(): raise ValueError('Invalid labels or probabilities')
    tn,fp,fn,tp=confusion_matrix(y,p>=threshold,labels=[0,1]).ravel()
    return {'n':len(y),'events':int(y.sum()),'auc':float(roc_auc_score(y,p)) if len(np.unique(y))==2 else None,'ap':float(average_precision_score(y,p)) if len(np.unique(y))==2 else None,'brier':float(brier_score_loss(y,p)),'log_loss':float(log_loss(y,p,labels=[0,1])),'sensitivity':float(tp/(tp+fn)) if tp+fn else None,'specificity':float(tn/(tn+fp)) if tn+fp else None,'mean_probability':float(p.mean()),'event_rate':float(y.mean()),'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}

def shapley(predict,row,background):
    """Exact finite-background interventional Shapley values on probability scale.
    Enumerate all coalitions; missing features come jointly from background rows.
    """
    bg=np.asarray(background,float); row=np.asarray(row,float)
    if bg.ndim!=2 or row.shape!=(bg.shape[1],) or not len(bg) or bg.shape[1]>10: raise ValueError('Invalid background or row')
    d=bg.shape[1]; parts=[]
    for mask in range(1<<d):
        block=bg.copy(); cols=[j for j in range(d) if mask&(1<<j)];block[:,cols]=row[cols];parts.append(block)
    pred=np.asarray(predict(pd.DataFrame(np.vstack(parts),columns=background.columns)),float).reshape(1<<d,len(bg)); v=pred.mean(axis=1)
    phi=np.zeros(d)
    for j in range(d):
        for mask in range(1<<d):
            if mask&(1<<j): continue
            k=mask.bit_count();w=1/(d*math.comb(d-1,k));phi[j]+=w*(v[mask|(1<<j)]-v[mask])
    return float(v[0]),phi,float(v[-1])

def permutation(predict,x,y,seed=SEED,repeats=8):
    rng=np.random.default_rng(seed);base=roc_auc_score(y,predict(x)); out=[]
    for f in x.columns:
        drops=[]
        for _ in range(repeats):
            shuffled=x.copy();shuffled[f]=rng.permutation(shuffled[f].to_numpy());drops.append(base-roc_auc_score(y,predict(shuffled)))
        out.append({'feature':f,'mean_drop':float(np.mean(drops)),'sd':float(np.std(drops,ddof=1))})
    return sorted(out,key=lambda r:-r['mean_drop'])
