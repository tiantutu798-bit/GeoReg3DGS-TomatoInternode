"""Separate local sklearn runtime. No reference readers or training on held-out plants."""
import sys,json
from pathlib import Path
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier
import sklearn
p=Path(sys.argv[1])
job=json.loads((p/'job.json').read_text())
def load(k):
    return np.load(k,allow_pickle=False)
z=load(job['training'])
dates=z['dates']
mask=~np.isin(dates,job['exclude'])
assert not set(dates[mask]).intersection(job['exclude'])
assert set(z['plant'])=={'BFS'} and len(np.unique(z['y'][mask]))==2
f=ExtraTreesClassifier(n_estimators=192,min_samples_leaf=3,max_features='sqrt',
                       class_weight='balanced',random_state=792,n_jobs=1)
f.fit(z['X'][mask],z['y'][mask])
out={}
for d,k in job['test'].items():
    x=load(k)['X']
    out[d]=f.predict_proba(x)[:,1].tolist() if len(x) else []
with (p/'probabilities.json').open('x') as stream:
    json.dump(dict(pred=out,train_dates=sorted(set(dates[mask].tolist())),sklearn=sklearn.__version__,
        importance=f.feature_importances_.tolist()),stream,allow_nan=False)
