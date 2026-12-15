"""Local browser dashboard. Run python server.py; network refresh is optional."""
from pathlib import Path
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from datetime import datetime, date
from zoneinfo import ZoneInfo
import json, io, zipfile, tempfile, shutil, threading, uuid, argparse, urllib.request
import pandas as pd
import joblib
from model import ROOT, SCHEMA, WINDOW, LAGS, prepare, load_raw, score, train
LOCK=threading.RLock(); STATE=ROOT/'state.json'; MAX_UPLOAD=25*1024*1024

def active():
    if STATE.exists():
        s=json.loads(STATE.read_text());return ROOT/s['data'],ROOT/s['artifacts']
    return ROOT/'data/raw',ROOT/'artifacts'
def commit(data,artifacts):
    tmp=STATE.with_suffix('.tmp');tmp.write_text(json.dumps({'data':str(data.relative_to(ROOT)),'artifacts':str(artifacts.relative_to(ROOT))}));tmp.replace(STATE)
def should_retrain(latest,cutoff,force=False):return force or (pd.Timestamp(latest)-pd.Timestamp(cutoff)).days>=7

def status():
    with LOCK:
        data,art=active();r=json.loads((art/'report.json').read_text());b=joblib.load(art/'model.joblib');g,stats=prepare(data);x=g[b['features']].tail(WINDOW).to_numpy().reshape(1,-1);pred=int(b['model'].predict(x)[0]);s=float(score(b['model'],x)[0]);latest=str(g.Date.iloc[-1].date());age=(date.today()-pd.Timestamp(latest).date()).days
        history=g[['Date','GoldClose']].tail(120).assign(Date=lambda d:d.Date.dt.strftime('%Y-%m-%d')).to_dict('records')
        return {'model':b['name'],'variant':b['variant'],'cutoff':b['cutoff'],'latest':latest,'close':float(g.GoldClose.iloc[-1]),'prediction':pred,'score':s,'score_type':b['score_type'],'age':age,'data':stats,'history':history,'source_dates':{c:str(g[c+'ObservedDate'].iloc[-1].date()) for c in LAGS},'results':[{k:v for k,v in z.items() if k!='folds'} for z in r['results']],'baselines':r['baselines'],'selected':r['selected'],'train_last_target':r['train_last_target'],'test_from':r['test_from'],'test_last_target':r['test_last_target'],'n_train':r['n_train'],'n_test':r['n_test']}

def read_zip(payload,folder):
    with zipfile.ZipFile(io.BytesIO(payload)) as z:
        names={}
        for member in z.infolist():
            basename=Path(member.filename).name
            if basename in SCHEMA:
                if basename in names or member.file_size>MAX_UPLOAD:raise ValueError('Duplicate or oversized CSV in ZIP')
                names[basename]=member
        if set(names)!=set(SCHEMA):raise ValueError('ZIP must contain gold.csv, dxy.csv, oil.csv, fed_rate.csv')
        for name,member in names.items():(folder/name).write_bytes(z.read(member))

def fetch_online(folder):
    try:import yfinance as yf
    except ImportError:raise RuntimeError('Install optional yfinance: python -m pip install yfinance')
    cutoff=datetime.now(ZoneInfo('America/New_York')).date().isoformat()
    for symbol,name,close in [('GC=F','gold.csv','GoldClose'),('DX-Y.NYB','dxy.csv','DXYClose')]:
        df=yf.Ticker(symbol).history(start='2008-01-01',end=cutoff,interval='1d',auto_adjust=False,timeout=30)
        if df.empty:raise RuntimeError(f'No data from {symbol}')
        df=df.reset_index();df['Date']=pd.to_datetime(df['Date']).dt.strftime('%Y-%m-%d');df=df.rename(columns={'Close':close})
        df[['Date','Open','High','Low',close,'Volume']].dropna(subset=[close]).to_csv(folder/name,index=False)
    def download(url):
        with urllib.request.urlopen(urllib.request.Request(url,headers={'User-Agent':'GoldTrend-course-project/1.0'}),timeout=30) as r:return pd.read_csv(io.BytesIO(r.read()))
    d=download('https://datahub.io/core/oil-prices/_r/-/data/brent-daily.csv').rename(columns={'Price':'OilPrice'});d[['Date','OilPrice']].dropna().to_csv(folder/'oil.csv',index=False)
    d=download('https://fred.stlouisfed.org/graph/fredgraph.csv?id=DFF');d.columns=['Date','FedRate'];d['FedRate']=pd.to_numeric(d.FedRate,errors='coerce');d.dropna().to_csv(folder/'fed_rate.csv',index=False)

def update(kind,payload=b'',force=False):
    with LOCK:
        old_data,old_art=active();b=joblib.load(old_art/'model.joblib');old,old_stats=load_raw(old_data)
        if kind=='retrain':
            new_data=old_data; changed={s['file']:s['sha256'] for s in old_stats}!=b['raw_hashes']
            if not changed:return 'No changed data since the last training; retraining skipped.'
        version=ROOT/'versions'/uuid.uuid4().hex;version.mkdir(parents=True);new_data=version/'raw';new_data.mkdir();new_art=version/'artifacts'
        try:
            if kind=='upload':read_zip(payload,new_data)
            elif kind=='online':fetch_online(new_data)
            elif kind=='retrain':
                for name in SCHEMA:shutil.copy2(old_data/name,new_data/name)
            else:raise ValueError('Unknown update type')
            new,stats=load_raw(new_data)
            for name in SCHEMA:
                # Require full history, rather than silently replacing it with a truncated series.
                if not set(old[name].Date).issubset(set(new[name].Date)):raise ValueError(f'{name}: update loses historical observations')
                if new[name].Date.max()>pd.Timestamp(date.today()):raise ValueError(f'{name}: contains future dates')
            g,_=prepare(new_data);latest=str(g.Date.iloc[-1].date());changed=any(not old[n].equals(new[n]) for n in SCHEMA)
            if not changed and kind!='retrain':shutil.rmtree(version);return 'No new or revised data; existing model kept.'
            if should_retrain(latest,b['cutoff'],force or kind=='retrain'):
                train(new_data,new_art);commit(new_data,new_art);return 'Data updated and models retrained successfully.'
            commit(new_data,old_art);return 'Data updated. Model retained until the 7-day threshold or manual retraining.'
        except Exception:
            shutil.rmtree(version,ignore_errors=True);raise

class Handler(BaseHTTPRequestHandler):
    def send(self,body,typ='application/json; charset=utf-8',code=200):
        self.send_response(code);self.send_header('Content-Type',typ);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
    def response(self,data,code=200):self.send(json.dumps(data,ensure_ascii=False,allow_nan=False).encode(),code=code)
    def do_GET(self):
        try:
            if self.path=='/':return self.send((ROOT/'web/index.html').read_bytes(),'text/html; charset=utf-8')
            if self.path=='/api/status':return self.response(status())
            return self.response({'error':'Not found'},404)
        except Exception as e:self.response({'error':str(e)},500)
    def do_POST(self):
        try:
            # Local-only service: reject cross-origin browser writes.
            origin=self.headers.get('Origin');host=self.headers.get('Host')
            if origin and origin!=f'http://{host}':return self.response({'error':'Origin not allowed'},403)
            kind={'/api/upload':'upload','/api/online':'online','/api/retrain':'retrain'}.get(self.path)
            if not kind:return self.response({'error':'Not found'},404)
            n=int(self.headers.get('Content-Length','0'))
            if n<0 or n>MAX_UPLOAD:return self.response({'error':'Upload too large'},413)
            msg=update(kind,self.rfile.read(n));return self.response({'message':msg,'status':status()})
        except Exception as e:self.response({'error':str(e)},400)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--port',type=int,default=8501);a=p.parse_args();print(f'GoldTrend: http://127.0.0.1:{a.port}',flush=True);ThreadingHTTPServer(('127.0.0.1',a.port),Handler).serve_forever()
