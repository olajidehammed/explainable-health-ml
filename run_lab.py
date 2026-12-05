"""Train and evaluate on disjoint synthetic partitions; export static report."""
import argparse,json,html,csv
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve, precision_recall_curve
from sklearn.calibration import calibration_curve
from ml import *
ROOT=Path(__file__).resolve().parent

def run(out,n=2400,seed=SEED):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    x,y=generate(n,seed);fit,cal,test=split(y,seed)
    models,cv,selected,calibrator=train(x,y,fit,cal,seed);xt=x.iloc[test];yt=y[test];model=models[selected]
    pred=lambda X:calibrated(model,calibrator,X)
    probs={'Prevalence baseline':np.full(len(test),y[fit].mean())}
    probs.update({name:m.predict_proba(xt)[:,1] for name,m in models.items()});probs['Selected + calibration']=pred(xt)
    score={name:metrics(yt,p) for name,p in probs.items()}
    p=probs['Selected + calibration']; groups={}
    for label,mask in [('Age 18–39',xt.age<40),('Age 40–59',(xt.age>=40)&(xt.age<60)),('Age 60–80',xt.age>=60),('Access barrier absent',xt.access_barrier==0),('Access barrier present',xt.access_barrier==1)]:
        mask=mask.to_numpy();groups[label]=metrics(yt[mask],p[mask]) if mask.any() else None
    importance=permutation(pred,xt,yt,seed)
    background=x.iloc[fit].sample(n=32,random_state=seed);examples=[]
    for j in range(min(8,len(test))):
        base,phi,prob=shapley(pred,xt.iloc[j],background)
        if abs(base+phi.sum()-prob)>1e-10 or abs(prob-p[j])>1e-10:raise RuntimeError('Shapley additivity failed')
        examples.append({'id':f'SYN-{test[j]+1:04}','base':base,'probability':prob,'features':[{ 'name':f,'value':None if np.isnan(v) else float(v),'contribution':float(a)} for f,v,a in zip(FEATURES,xt.iloc[j],phi)]})
    report={'n':n,'seed':seed,'split':{'training':len(fit),'calibration':len(cal),'test':len(test)},'selected':selected,'threshold':THRESHOLD,'cv':cv,'metrics':score,'subgroups':groups,'importance':importance,'explanations':examples,'background_n':32}
    (out/'results.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    with (out/'test_predictions.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['synthetic_id','observed_missed','raw_selected_probability','calibrated_probability']);w.writerows((f'SYN-{i+1:04}',int(t),float(raw),float(pr)) for i,t,raw,pr in zip(test,yt,probs[selected],p))
    # Evaluation charts only; no test-set fitting or tuning.
    fig,ax=plt.subplots(figsize=(7,4.1));
    for name,pr in probs.items():
        fpr,tpr,_=roc_curve(yt,pr);ax.plot(fpr,tpr,label=f'{name} ({score[name]["auc"]:.3f})')
    ax.set(xlabel='False positive rate',ylabel='True positive rate',title='Held-out ROC curves');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'roc.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.1));
    for name,pr in probs.items():
        precision,recall,_=precision_recall_curve(yt,pr);ax.plot(recall,precision,label=f'{name} ({score[name]["ap"]:.3f})')
    ax.set(xlabel='Recall',ylabel='Precision',title='Held-out precision–recall curves');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'pr.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(6,4.1));ax.plot([0,1],[0,1],'--',label='Perfect calibration');
    for name in [selected,'Selected + calibration']:
        obs,mean=calibration_curve(yt,probs[name],n_bins=8,strategy='quantile');ax.plot(mean,obs,'o-',label=name)
    ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted probability',ylabel='Observed event fraction',title='Held-out reliability diagram');ax.legend(fontsize=8);fig.tight_layout();fig.savefig(out/'calibration.png',dpi=150);plt.close(fig)
    fig,ax=plt.subplots(figsize=(7,4.1));ax.barh([i['feature'] for i in importance][::-1],[i['mean_drop'] for i in importance][::-1],xerr=[i['sd'] for i in importance][::-1]);ax.axvline(0,color='black',lw=.8);ax.set(xlabel='ROC-AUC decrease (mean ± permutation SD)',title='Held-out permutation importance');fig.tight_layout();fig.savefig(out/'importance.png',dpi=150);plt.close(fig)
    (out/'index.html').write_text((ROOT/'template.html').read_text().replace('/*__DATA__*/{}',json.dumps(report,allow_nan=False).replace('<','\\u003c')),encoding='utf-8')
    print(json.dumps({'selected':selected,'split':report['split'],'cv':cv,'metrics':score},indent=2))
    return report
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--out',default='reports');a.add_argument('--n',type=int,default=2400);a.add_argument('--seed',type=int,default=SEED);v=a.parse_args();run(v.out,v.n,v.seed)
