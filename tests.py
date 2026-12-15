import unittest, tempfile, io, zipfile, shutil, json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pandas as pd
import joblib
import model, server

class TestData(unittest.TestCase):
    @classmethod
    def setUpClass(cls):cls.g,cls.stats=model.prepare()
    def test_labels_and_window(self):
        g=self.g; X,y,d,t=model.samples(g,model.RAW);self.assertEqual(X.shape,(4724,420));self.assertTrue(pd.isna(g.Target.iloc[-1]));np.testing.assert_allclose(X[0],g[model.RAW].iloc[:30].to_numpy().ravel(),equal_nan=True);self.assertEqual(y[0],int(g.GoldClose.iloc[30]>g.GoldClose.iloc[29]));self.assertEqual(t.iloc[0],g.Date.iloc[30]);np.testing.assert_array_equal(y,(g.GoldClose.shift(-1).iloc[29:-1].to_numpy()>g.GoldClose.iloc[29:-1].to_numpy()).astype(int))
    def test_asof_and_split(self):
        g=self.g
        for c,lag in model.LAGS.items():self.assertTrue((g[c+'AvailableDate']<=g.Date).all());self.assertTrue(((g[c+'AvailableDate']-g[c+'ObservedDate']).dt.days==lag).all())
        _,y,d,t=model.samples(g,model.REL);k=int(len(y)*.8);self.assertLess(t.iloc[k-2],d.iloc[k]);self.assertEqual(len(y)-k,945)
    def test_no_future_feature_dependency(self):
        g=self.g
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)
            for name in model.SCHEMA:
                d=pd.read_csv(model.ROOT/'data/raw'/name);d=d[d.Date<='2024-01-31'];d.to_csv(p/name,index=False)
            past,_=model.prepare(p);actual=g.loc[g.Date<=pd.Timestamp('2024-01-31'),model.RAW+model.REL].to_numpy();np.testing.assert_allclose(past[model.RAW+model.REL].to_numpy(),actual,equal_nan=True,rtol=1e-10)
    def test_pipeline(self):
        for n in model.NAMES:self.assertEqual(list(model.make_model(n).named_steps),['imputer','scaler','model'])
    def test_bundle(self):
        s=server.status();self.assertEqual(s['model'],'Logistic Regression');self.assertEqual(s['latest'],'2026-12-11');self.assertEqual(s['prediction'],0);self.assertTrue(0<=s['score']<=1)
    def test_retrain_threshold(self):
        self.assertFalse(server.should_retrain('2026-12-07','2026-12-01'));self.assertTrue(server.should_retrain('2026-12-08','2026-12-01'));self.assertTrue(server.should_retrain('2026-12-02','2026-12-01',True))
    def test_zip_reject(self):
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(zipfile.BadZipFile):server.read_zip(b'bad',Path(td))
            b=io.BytesIO()
            with zipfile.ZipFile(b,'w') as z:z.writestr('gold.csv','Date,GoldClose\n')
            with self.assertRaises(ValueError):server.read_zip(b.getvalue(),Path(td))
    def test_update_transaction(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);old=root/'data/raw';old.mkdir(parents=True);art=root/'artifacts';art.mkdir()
            for n in model.SCHEMA:
                d=pd.read_csv(model.ROOT/'data/raw'/n);d[d.Date<='2026-12-01'].to_csv(old/n,index=False)
            bundle=joblib.load(model.ROOT/'artifacts/model.joblib');bundle['cutoff']='2026-12-01';joblib.dump(bundle,art/'model.joblib')
            b=io.BytesIO()
            with zipfile.ZipFile(b,'w') as z:
                for n in model.SCHEMA:z.write(model.ROOT/'data/raw'/n,n)
            with patch.object(server,'ROOT',root),patch.object(server,'STATE',root/'state.json'):
                with patch.object(server,'train',side_effect=RuntimeError('simulated failure')) as f:
                    with self.assertRaises(RuntimeError):server.update('upload',b.getvalue());self.assertFalse(server.STATE.exists());f.assert_called_once()
                def fake_train(data,out):out.mkdir();(out/'test-marker').write_text('mock only')
                with patch.object(server,'train',side_effect=fake_train) as f:
                    self.assertIn('retrained',server.update('upload',b.getvalue()));f.assert_called_once();self.assertTrue(server.STATE.exists());self.assertTrue((server.active()[1]/'test-marker').exists())
if __name__=='__main__':unittest.main(verbosity=2)
