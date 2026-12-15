"""Gold Futures direction: reproducible chronological experiment."""
from pathlib import Path
import os, json, warnings, hashlib
os.environ.setdefault('OMP_NUM_THREADS','2'); os.environ.setdefault('OPENBLAS_NUM_THREADS','2'); os.environ.setdefault('MKL_NUM_THREADS','2')
import numpy as np
import pandas as pd
import joblib
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import TimeSeriesSplit
from sklearn.metrics import accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score, roc_auc_score, confusion_matrix, roc_curve
from sklearn.exceptions import ConvergenceWarning
from xgboost import XGBClassifier
from threadpoolctl import threadpool_limits
ROOT=Path(__file__).resolve().parent
SEED=42; WINDOW=30
SCHEMA={'gold.csv':['Date','Open','High','Low','GoldClose','Volume'],'dxy.csv':['Date','DXYClose'],'oil.csv':['Date','OilPrice'],'fed_rate.csv':['Date','FedRate']}
RAW=['GoldClose','Open','High','Low','Volume','SMA7','SMA14','EMA7','EMA14','Bollinger14Lower','Bollinger14Upper','OilPrice','FedRate','DXY']
REL=['GoldReturn','OpenRel','HighRel','LowRel','LogVolumeChange','SMA7Rel','SMA14Rel','EMA7Rel','EMA14Rel','Bollinger14LowerRel','Bollinger14UpperRel','OilReturn','FedRate','DXYReturn']
LAGS={'DXY':1,'OilPrice':7,'FedRate':2}
NAMES=['Logistic Regression','Random Forest','SVM','XGBoost','Neural Network']

def load_raw(folder=ROOT/'data/raw'):
    out={}; stats=[]
    for name,cols in SCHEMA.items():
        f=Path(folder)/name; d=pd.read_csv(f)
        if not set(cols)<=set(d): raise ValueError(f'{name}: missing columns {set(cols)-set(d)}')
        d=d[cols].copy(); d['Date']=pd.to_datetime(d.Date,format='%Y-%m-%d',errors='raise')
        if d.Date.isna().any() or d.Date.duplicated().any(): raise ValueError(f'{name}: missing or duplicate dates')
        for c in cols[1:]: d[c]=pd.to_numeric(d[c],errors='raise').replace([np.inf,-np.inf],np.nan)
        d=d.sort_values('Date').reset_index(drop=True)
        if d.empty: raise ValueError(f'{name}: empty')
        stats.append({'file':name,'rows':len(d),'from':str(d.Date.min().date()),'to':str(d.Date.max().date()),'missing':int(d.isna().sum().sum()),'sha256':hashlib.sha256(f.read_bytes()).hexdigest()});out[name]=d
    g=out['gold.csv']; c=['GoldClose','Open','High','Low']
    if g[c].isna().any().any() or (g[c]<=0).any().any() or (g.Volume.dropna()<0).any(): raise ValueError('Invalid gold price or volume')
    return out,stats

def prepare(folder=ROOT/'data/raw'):
    data,stats=load_raw(folder); g=data['gold.csv'].copy(); p=g.GoldClose
    bad_range=(g.High<g.Low)|(g.Open<g.Low)|(g.Open>g.High)
    g['InvalidRange']=bad_range; g.loc[bad_range,['High','Low']]=np.nan
    for span in [7,14]:
        g[f'SMA{span}']=p.rolling(span,min_periods=span).mean();g[f'EMA{span}']=p.ewm(span=span,adjust=False,min_periods=span).mean()
    sd=p.rolling(14,min_periods=14).std(ddof=1);g['Bollinger14Lower']=g.SMA14-2*sd;g['Bollinger14Upper']=g.SMA14+2*sd
    for file,col,original in [('dxy.csv','DXY','DXYClose'),('oil.csv','OilPrice','OilPrice'),('fed_rate.csv','FedRate','FedRate')]:
        d=data[file].rename(columns={'Date':col+'ObservedDate',original:col}).dropna(subset=[col]).copy()
        d[col+'AvailableDate']=d[col+'ObservedDate']+pd.to_timedelta(LAGS[col],unit='D')
        g=pd.merge_asof(g,d,left_on='Date',right_on=col+'AvailableDate',direction='backward')
        assert (g[col+'AvailableDate'].dropna()<=g.loc[g[col+'AvailableDate'].notna(),'Date']).all()
    p=g.GoldClose;g['GoldReturn']=p.pct_change(fill_method=None)
    for c in ['Open','High','Low','SMA7','SMA14','EMA7','EMA14','Bollinger14Lower','Bollinger14Upper']:g[c+'Rel']=g[c]/p-1
    g['LogVolumeChange']=np.log1p(g.Volume).diff();g['OilReturn']=g.OilPrice.pct_change(fill_method=None);g['DXYReturn']=g.DXY.pct_change(fill_method=None)
    g['TargetDate']=g.Date.shift(-1);n=p.shift(-1);g['Target']=np.where(n.notna(),(n>p).astype(int),np.nan)
    return g.iloc[13:].reset_index(drop=True).replace([np.inf,-np.inf],np.nan),stats

def samples(g,cols):
    a=g[cols].to_numpy(float);ends=np.arange(WINDOW-1,len(g)-1)
    X=np.stack([a[t-WINDOW+1:t+1].ravel() for t in ends]);y=g.Target.iloc[ends].astype(int).to_numpy()
    return X,y,g.Date.iloc[ends].reset_index(drop=True),g.TargetDate.iloc[ends].reset_index(drop=True)

def make_model(name):
    est={'Logistic Regression':lambda:LogisticRegression(C=.05,max_iter=1000,random_state=SEED),'Random Forest':lambda:RandomForestClassifier(n_estimators=70,max_depth=6,min_samples_leaf=15,max_features='sqrt',n_jobs=2,random_state=SEED),'SVM':lambda:SVC(C=.3,kernel='rbf',gamma='scale',cache_size=512,random_state=SEED),'XGBoost':lambda:XGBClassifier(n_estimators=70,max_depth=2,learning_rate=.04,subsample=.8,colsample_bytree=.7,reg_lambda=5,min_child_weight=10,tree_method='hist',eval_metric='logloss',n_jobs=2,random_state=SEED),'Neural Network':lambda:MLPClassifier(hidden_layer_sizes=(32,16),activation='relu',solver='adam',alpha=.01,batch_size=64,learning_rate_init=.0005,max_iter=40,random_state=SEED,early_stopping=False)}
    return Pipeline([('imputer',SimpleImputer(strategy='median')),('scaler',StandardScaler()),('model',est[name]())])

def score(m,x):return m.predict_proba(x)[:,1] if hasattr(m,'predict_proba') else m.decision_function(x)
def metrics(y,p,s):return dict(accuracy=float(accuracy_score(y,p)),balanced_accuracy=float(balanced_accuracy_score(y,p)),precision=float(precision_score(y,p,zero_division=0)),recall=float(recall_score(y,p,zero_division=0)),f1=float(f1_score(y,p,zero_division=0)),auc=float(roc_auc_score(y,s)),confusion=confusion_matrix(y,p,labels=[0,1]).tolist())
def fit_quiet(m,x,y):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore',ConvergenceWarning)
        with threadpool_limits(limits=2):m.fit(x,y)
    return m

def train(folder=ROOT/'data/raw',out=ROOT/'artifacts',verbose=True):
    out=Path(out);out.mkdir(parents=True,exist_ok=True);g,stats=prepare(folder);results=[];predictions={};curves={}
    X0,y,dates,targets=samples(g,RAW);split=int(len(y)*.8);train_idx=np.arange(split-1);test_idx=np.arange(split,len(y));assert targets.iloc[train_idx[-1]]<dates.iloc[test_idx[0]]
    cv=TimeSeriesSplit(n_splits=5,gap=1); variants={'raw':RAW,'relative':REL}; xs={k:samples(g,v)[0] for k,v in variants.items()}
    for variant,X in xs.items():
        for name in NAMES:
            folds=[]
            for tr,va in cv.split(train_idx):
                assert targets.iloc[tr[-1]]<dates.iloc[va[0]]
                m=fit_quiet(make_model(name),X[tr],y[tr]);pr=m.predict(X[va]);sc=score(m,X[va]);folds.append({'train_end':str(targets.iloc[tr[-1]].date()),'validation_start':str(dates.iloc[va[0]].date()),'validation_end':str(targets.iloc[va[-1]].date()),**metrics(y[va],pr,sc)})
            vals=[a['balanced_accuracy'] for a in folds];entry={'model':name,'variant':variant,'cv_balanced_accuracy':float(np.mean(vals)),'cv_std':float(np.std(vals)),'folds':folds};results.append(entry)
            if verbose:print(f'{variant:8} {name:20} CV BA={entry["cv_balanced_accuracy"]:.4f}',flush=True)
    win=max(results,key=lambda r:r['cv_balanced_accuracy']);selected=(win['variant'],win['model'])
    for e in results:
        X=xs[e['variant']];name=e['model'];key=e['variant']+' / '+name;m=fit_quiet(make_model(name),X[train_idx],y[train_idx]);pr=m.predict(X[test_idx]);sc=score(m,X[test_idx]);e.update(metrics(y[test_idx],pr,sc));predictions[key]=pr;fpr,tpr,_=roc_curve(y[test_idx],sc);curves[key]=(fpr,tpr)
        if verbose:print(f'{key}: test BA={e["balanced_accuracy"]:.4f} AUC={e["auc"]:.4f}',flush=True)
    majority=int(y[train_idx].mean()>=.5);persist=(g.GoldClose.diff().iloc[np.arange(WINDOW-1,len(g)-1)]>0).astype(int).to_numpy();baselines=[]
    for name,pr in [('Majority (train)',np.full(len(test_idx),majority)),('Persistence',persist[test_idx])]:baselines.append({'model':name,**metrics(y[test_idx],pr,pr)});predictions[name]=pr
    cols=variants[selected[0]];production=fit_quiet(make_model(selected[1]),xs[selected[0]],y);latest=g[cols].tail(WINDOW).to_numpy().reshape(1,-1);pred=int(production.predict(latest)[0]);s=float(score(production,latest)[0]);bundle={'model':production,'features':cols,'variant':selected[0],'name':selected[1],'cutoff':str(g.Date.iloc[-1].date()),'window':WINDOW,'score_type':'decision_score' if selected[1]=='SVM' else 'model_probability','raw_hashes':{a['file']:a['sha256'] for a in stats}}
    report={'data':stats,'lags_calendar_days':LAGS,'window':WINDOW,'features_raw':RAW,'features_relative':REL,'n_samples':len(y),'n_train':len(train_idx),'n_test':len(test_idx),'train_from':str(dates.iloc[0].date()),'train_last_target':str(targets.iloc[train_idx[-1]].date()),'test_from':str(dates.iloc[test_idx[0]].date()),'test_last_target':str(targets.iloc[-1].date()),'train_up_rate':float(y[train_idx].mean()),'test_up_rate':float(y[test_idx].mean()),'missing_after_join':{c:int(g[c].isna().sum()) for c in RAW+REL},'n_equal':int((g.GoldClose.diff()==0).sum()),'invalid_range_rows':int(g.InvalidRange.sum()),'results':results,'baselines':baselines,'selected':{'variant':selected[0],'model':selected[1]},'latest':{'date':bundle['cutoff'],'close':float(g.GoldClose.iloc[-1]),'prediction':pred,'score':s,'score_type':bundle['score_type'],'source_dates':{c:str(g[c+'ObservedDate'].iloc[-1].date()) for c in LAGS}}}
    g.to_csv(out/'processed.csv',index=False);pd.DataFrame({'Date':dates.iloc[test_idx].dt.strftime('%Y-%m-%d').values,'TargetDate':targets.iloc[test_idx].dt.strftime('%Y-%m-%d').values,'actual':y[test_idx],**predictions}).to_csv(out/'test_predictions.csv',index=False);pd.DataFrame([{k:v for k,v in r.items() if k!='folds'} for r in results]+baselines).to_csv(out/'metrics.csv',index=False)
    joblib.dump(bundle,out/'model.joblib',compress=3);(out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8');make_figures(g,report,curves,out);return report

def make_figures(g,r,curves,out):
    import matplotlib;matplotlib.use('Agg');import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family':'DejaVu Sans','axes.spines.top':False,'axes.spines.right':False,'figure.dpi':130})
    def save(n):plt.tight_layout();plt.savefig(out/n,bbox_inches='tight');plt.close()
    plt.figure(figsize=(9,3.4));plt.plot(g.Date,g.GoldClose,lw=1);plt.axvline(pd.Timestamp(r['test_from']),color='#9b6b18',ls='--',label='Holdout starts');plt.ylabel('USD / troy oz');plt.title('Gold futures closing price');plt.legend();save('gold_history.png')
    plt.figure(figsize=(9,4));x=np.arange(len(NAMES));raw=[a['cv_balanced_accuracy'] for a in r['results'] if a['variant']=='raw'];rel=[a['cv_balanced_accuracy'] for a in r['results'] if a['variant']=='relative'];plt.bar(x-.18,raw,.36,label='Absolute');plt.bar(x+.18,rel,.36,label='Relative');plt.axhline(.5,ls='--',color='gray');plt.xticks(x,['Logistic','RF','SVM','XGB','MLP']);plt.ylim(0,.65);plt.ylabel('Mean CV balanced accuracy');plt.legend();save('cv_comparison.png')
    plt.figure(figsize=(9,4));chosen=[a for a in r['results'] if a['variant']==r['selected']['variant']]+r['baselines'];x=np.arange(len(chosen));plt.bar(x-.17,[a['accuracy'] for a in chosen],.34,label='Accuracy');plt.bar(x+.17,[a['balanced_accuracy'] for a in chosen],.34,label='Balanced accuracy');plt.axhline(.5,ls='--',color='gray');plt.xticks(x,['LR','RF','SVM','XGB','MLP','Majority','Persistence']);plt.ylim(0,.75);plt.legend();save('test_comparison.png')
    plt.figure(figsize=(6,5))
    for a in chosen[:5]:
        fpr,tpr=curves[a['variant']+' / '+a['model']];plt.plot(fpr,tpr,label=f"{a['model']} ({a['auc']:.3f})",lw=1.3)
    plt.plot([0,1],[0,1],'--',color='gray');plt.xlabel('False positive rate');plt.ylabel('True positive rate');plt.legend(fontsize=8);save('roc.png')
    w=next(a for a in r['results'] if a['model']==r['selected']['model'] and a['variant']==r['selected']['variant']);mat=np.array(w['confusion']);plt.figure(figsize=(4.6,3.8));plt.imshow(mat,cmap='Blues');plt.xticks([0,1],['Non-up','Up']);plt.yticks([0,1],['Non-up','Up']);plt.xlabel('Predicted');plt.ylabel('Actual')
    for i in range(2):
        for j in range(2):plt.text(j,i,str(mat[i,j]),ha='center',va='center',color='white' if mat[i,j]>(mat.min()+mat.max())/2 else 'black',fontsize=15)
    save('confusion.png')

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=ROOT/'data/raw');p.add_argument('--out',type=Path,default=ROOT/'artifacts');a=p.parse_args();train(a.data,a.out)
