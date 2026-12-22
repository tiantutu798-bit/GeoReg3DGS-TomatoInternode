"""Common I/O, frozen model adapters and input verification."""
from pathlib import Path
import sys,os,hashlib,datetime,subprocess,json,csv,shutil,struct,itertools,math,traceback,types
from collections import Counter,defaultdict
from importlib import import_module
import numpy as np
import cv2
from plyfile import PlyData
from scipy.spatial import cKDTree
K=Path(__file__).resolve().parent
P=K.parent
E=P.parent
R=E.parents[1]
A=P/'P1_archive/data'
S=E/'scripts'
sys.path[:0]=[str(A/'01_scripts'),str(S)]
import p1 as h
from p1 import sha,resolve,require
import stage5_pcc_v4_centerline as cl
import ita_registration as reg
seq=import_module('19_ita_multiday_recovery_v7_3')
sc=import_module('20_ita_scoring')
sc.EXP=R
sc.TAUS=(2.5,)
cv2.setNumThreads(1)
sc.cv2=types.SimpleNamespace(imread=lambda p,*a:cv2.imread(str(track(p)),*a),
    IMREAD_GRAYSCALE=cv2.IMREAD_GRAYSCALE,distanceTransform=cv2.distanceTransform,DIST_L2=cv2.DIST_L2)
PY=Path(sys.executable)
GS=Path.home()/'TJR-M5-Validation/venv/bin/python'
RF=Path.home()/'Documents/开发工具/environments/science-plot/bin/python'
BS='20261208_stage6_lopo_v3'
DAYS=['2025-'+x for x in ('06-12','06-17','06-20','06-24','06-26','07-16','07-21','07-29')]
ABL=DAYS[::3]
FOLDS={'BFS':3,'CH':1,'BBH':2}
ARCP='reference/05/第一阶段补齐_20261201/pgt_arc_path_qualification.csv'
ROSTER='reference/07/20261203_v3_4_3fold/eligible_pairs_detailed_v3_4.csv'
UP=A/'04_historical_audit/historical_B2.csv'
new=None
seen={}
def track(p):
    p=resolve(p)
    if new is not None and not p.is_relative_to(new) and p not in seen:
        seen[p]=sha(p)
    return p
def read(p):return json.loads(track(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with track(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def clean(x):
    if isinstance(x,dict):return {str(k):clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple)):return [clean(z) for z in x]
    if isinstance(x,Path):return str(x)
    if hasattr(x,'tolist'):return clean(x.tolist())
    if isinstance(x,float) and not math.isfinite(x):return None
    return x
def put(p,s):
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('x',encoding='utf-8') as f:f.write(s)
def save(p,z):put(p,json.dumps(clean(z),ensure_ascii=False,allow_nan=False,indent=2))
def table(p,data):
    data=clean(list(data))
    require(data,'空表 '+str(p))
    p.parent.mkdir(exist_ok=True,parents=True)
    with p.open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)))
        w.writeheader()
        for r in data:w.writerow({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(dict,list)) else v for k,v in r.items()})
def checkhash(base,files):
    for f,digest in files.items():
        p=base/f
        require(p.is_file() and sha(p)==digest,'哈希不符 '+str(p))
def seal(p):
    files={str(f.relative_to(p)):sha(f) for f in sorted(p.rglob('*')) if f.is_file() and not f.is_symlink()}
    require(files,'empty seal')
    save(p/'seal.json',files)
    checkhash(p,files)
def checked(p):
    b=json.loads((p/'seal.json').read_text())
    checkhash(p,b)
    return b
def run(args,folder,timeout=14400):
    folder.mkdir(exist_ok=True,parents=True)
    print('子任务',folder.name,flush=True)
    with (folder/'run.log').open('xb') as f:
        ret=subprocess.run(list(map(str,args)),cwd=folder,stdout=f,stderr=subprocess.STDOUT,timeout=timeout)
    if ret.returncode:raise RuntimeError(str(folder/'run.log')+'\n'+(folder/'run.log').read_text(errors='replace')[-1400:])
def launch(directory):
    global new
    new=directory
    h.track=track
    for p in sorted(K.glob('*.py')):track(p)
    for module in list(sys.modules.values()):
        path=getattr(module,'__file__',None)
        if path and Path(path).parent in (S,A/'01_scripts'):track(path)
    for f in ['stage6_v3_pcc_e7.py','stage5_pcc_b2_projection_probe.py']:track(S/f)
    track('configs/stage6_shared_cache_manifest_v3.json')
    track(A/'02_configs/frozen.json')
def finish(p):
    save(p/'inputs.json',{str(k):v for k,v in seen.items()})
    checkhash(Path('/'),{str(k):v for k,v in seen.items()})
def paths(plant,b='B2'):
    return E/f'results/35/{BS}/fold_{FOLDS[plant]}/{b}/tree/16/prediction/{b}/candidates_frozen.json'
def scans(plant,b='B2'):
    raw=read(paths(plant,b))
    require(raw['plant']==plant and raw['backend']==b,plant)
    return raw['scans']
def scanpaths(s):
    r=dict(s)
    for key in ['surface','poses','calibration','masks','input_directory']:
        if s.get(key):r[key]=str(resolve(s[key]))
    return r
def inv(plant):
    return {r['date']:r for r in rows('results/02/20261201_182014_ae571vez/scans.csv') if r['plant']==plant}
def reference(plant,d,s,rec):
    """Score after prediction. Use the historical trustworthy-registration rule."""
    if not rec:return None
    if not rec.get('graph'):
        if not rec.get('annotations'):return None
        root=E/'reference/06/20261202_v2_rooted_tree_3fold'/plant
        if not any(r['date']==d and r['reason']=='txt_semantic_fallback_no_json' for r in rows(root/'scans.csv')):return None
        v=import_module('20c_ita_scoring_v3_4')
        v.INVENTORY={(plant,d):dict(rec,annotations=str(track(R/rec['annotations'])))}
        v.refs=types.SimpleNamespace(led=types.SimpleNamespace(ROOTED=root.parent))
        v.EXP=R
        nodes={r['node_id']:[float(r[k+'_mm']) for k in 'xyz'] for r in rows(root/'nodes.csv') if r['date']==d}
        z=v.official_day(plant,d,s,nodes,{})
    else:
        z=sc.official_day(s,track(R/rec['graph']),track(R/rec['ply']))
    if not z['info']['usable']:return None
    return z
cfg=read(A/'02_configs/frozen.json')['parameters']
cache=read('configs/stage6_shared_cache_manifest_v3.json')['scans']
project=h.subset('stage5_pcc_b2_projection_probe.py',['project'],dict(np=np)).project
mvs=h.subset('stage6_v3_pcc_e7.py',['b1_view_map','azimuth_bit','b1_support'],
              dict(np=np,struct=struct,Path=Path,ROOT=E,load=read))
def bind(plant,gs):
    h.np=np;h.cfg=cfg;h.scans=gs;h.reg=reg;h.cl=cl;h.seq=seq;h.project=project
    h.cache={'BFS_'+d:cache[plant+'_'+d] for d in gs if plant+'_'+d in cache}
def pccinputs(plant,gs,requests):
    bind(plant,gs)
    data={};why={}
    for d,items in sorted(requests.items()):
        if not items:continue
        if len(gs[d]['stem'])<2:
            for k in items:why[k,d]='invalid_axis'
            continue
        a,b=h.crops_day(d,items)
        data.update({(k,d):v for k,v in a.items()})
        why.update({(k,d):v for k,v in b.items()})
    return data,why
def uid(r):return '|'.join(r[k] for k in ['plant','date_from','date_to','persistent_internode_id'])
def eligible(plant):
    rec=[r for r in rows(ROSTER) if r['plant']==plant and (r['metrology_chord_eligible']=='1' or r['same_source_arc_path_both_dates']=='1')]
    require(len(set(map(uid,rec)))==len(rec),plant+' duplicate keys')
    return rec
def arc_refs(plant):
    return {(r['scan_id'].split('_',1)[1],r['edge_id']):float(r['path_length_recomputed_mm']) for r in rows(ARCP)
            if r['scan_id'].startswith(plant+'_') and r['arc_reference_status']=='passes_same_source_path_screen'}
def upstream(plant):
    return {(uid(r),r['tier']):{'pose':'L1','metric_scale':'L2'}.get(r['first_failure'],'') for r in rows(UP) if r['plant']==plant and r['tier'] in ['same_source_arc','metric_chord']}
def sizes(plant):return {'BFS':(25,9),'CH':(27,10),'BBH':(0,3)}[plant]
def summary(rr):
    errs=[float(x['error']) for x in rr if x.get('error') not in ('',None)]
    out=dict(N=len(rr),full=len(errs),success=sum(r['status']=='success' for r in rr),
             MAE=np.mean(np.abs(errs)) if errs else None,RMSE=np.sqrt(np.mean(np.square(errs))) if errs else None,
             bias=np.mean(errs) if errs else None)
    n=len(rr)
    for i in range(1,7):
        a=sum(r['status']=='L'+str(i) for r in rr)
        out['L'+str(i)]=a;out['CFR'+str(i)]=a/n if n else None
        n-=a
    require(n==out['success'],'失效分母不闭合')
    return out
def stamp():return datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')

