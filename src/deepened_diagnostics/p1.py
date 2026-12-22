#!/usr/bin/env python3
"""COMPAG P1. Default is read-only preflight. Requires explicit --run for calculations."""
import os, sys
sys.dont_write_bytecode=True
for k in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','VECLIB_MAXIMUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[k]='1'
import argparse, ast, csv, hashlib, json, itertools, time, traceback, math, types, stat, shutil
from importlib import import_module
from pathlib import Path
from collections import Counter, defaultdict
from datetime import datetime
R = Path(os.environ.get("TOMATO_EXP_ROOT", str(Path.cwd())))
E=R/'实验阶段文件夹/实验'
OLD=R/'实验'
S=E/'scripts'
P=E/'compag_revision_phase2'
BATCH='20261208_stage6_lopo_v3'
F='20261207_stage5_pcc_formal_v4'
DIAG='REFERENCE_ENDPOINT_GEOMETRY_DIAGNOSTIC_ONLY'
TREE='TreeQSM_2.4.1_local_stem_adapter'
A='04_historical_audit'
B='05_pcc_fair_ablation'
C='06_nonuniform_growth'
D='07_bfs_recoverability'
OUT=None
seen={}
links={}
tracked={}
start=time.monotonic()
def require(ok,msg):
    if not ok: raise RuntimeError(str(msg))
def protect(event,args):
    if event=='open':
        if not isinstance(args[0],(str,bytes,os.PathLike)):return
        if not (args[2] & (os.O_CREAT|os.O_TRUNC|os.O_WRONLY|os.O_RDWR|os.O_APPEND)):return
    elif event in ('os.remove','os.rmdir','os.rename','os.symlink','os.link','os.chmod','os.truncate','os.system','subprocess.Popen','socket.connect'):
        raise PermissionError(event)
    elif event!='os.mkdir':return
    p=Path(os.fsdecode(args[0])).resolve()
    if OUT is None or not (p.is_relative_to(OUT) or (p==P and event=='os.mkdir')):
        raise PermissionError('拒绝写入 '+str(p))
def resolve(p):
    p=Path(p)
    if not p.is_absolute():p=E/p
    for _ in range(32):
        p=Path(os.path.normpath(p))
        if p.is_relative_to(OLD):p=E/p.relative_to(OLD)
        require(p.is_relative_to(R),p)
        cur=R
        parts=p.relative_to(R).parts
        for i,k in enumerate(parts):
            cur=cur/k
            if cur.is_symlink():
                target=os.readlink(cur)
                links[str(cur)]=target
                p=cur.parent/target/Path(*parts[i+1:])
                break
        else:
            require(cur.exists(),cur)
            return cur
    raise RuntimeError('链接循环 '+str(p))
def sha(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def track(p):
    p=resolve(p)
    if p not in tracked:
        t=p.stat()
        tracked[p]=(t.st_size,t.st_mtime_ns,t.st_ino)
    if OUT and p not in seen: seen[p]=sha(p)
    return p
def read(p):
    return json.loads(track(p).read_text(encoding='utf-8-sig'))
def rows(p):
    with track(p).open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def conv(x):
    if isinstance(x,Path):return str(x)
    if hasattr(x,'tolist'):return x.tolist()
    raise TypeError(type(x))
def dump(x):
    return json.dumps(x,ensure_ascii=False,default=conv,allow_nan=False,indent=2)
def write(name,content):
    path=OUT/name
    with path.open('x',encoding='utf-8') as f:f.write(content)
def save(name,data):write(name,dump(data))
def table(name,data):
    require(data,'无记录 '+name)
    with (OUT/name).open('x',encoding='utf-8-sig',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(dict.fromkeys(k for r in data for k in r)))
        w.writeheader()
        for row in data:
            w.writerow({k:json.dumps(v,default=conv) if isinstance(v,(list,tuple,dict)) else v for k,v in row.items()})
def log(msg):
    line=f'[{time.monotonic()-start:8.1f}s] {msg}'
    print(line,flush=True)
    if OUT:
        with (OUT/'10_logs/progress.log').open('a',encoding='utf-8') as f:print(line,file=f)
def subset(filename,names,env):
    # Only pure function definitions, no top-level driver, CLI, TreeQSM or file IO.
    p=track(S/filename)
    mod=ast.parse(p.read_text(encoding='utf-8'))
    body=[x for x in mod.body if isinstance(x,ast.FunctionDef) and x.name in names]
    require(set(names)=={x.name for x in body},filename)
    exec(compile(ast.Module(body=body,type_ignores=[]),str(p),'exec'),env)
    return types.SimpleNamespace(**{k:env[k] for k in names})
def key(r):
    return (r['plant'],r['date_from'],r['date_to'],r['persistent_internode_id'])
def ident(r):return '|'.join(key(r))
def fold(n,i):return E/f'results/{n}/{BATCH}/unblinded/fold_{i}'
def load_assets():
    global np,scipy,cv2,cl,mech,project,seq,score,reg,contract,cfg,hist,gate_rows,old_diag,roster,scans,cache,inv,dates,arc,truth,fx
    import numpy as np,scipy,cv2,plyfile
    from scipy.spatial.transform import Rotation
    from importlib.metadata import version
    cv2.setNumThreads(1)
    sys.path.insert(0,str(S))
    cl=import_module('stage5_pcc_v4_centerline')
    syn=import_module('stage5_pcc_synthetic')
    seq=import_module('19_ita_multiday_recovery_v7_3')
    score=import_module('20_ita_scoring')
    reg=import_module('ita_registration')
    score.EXP=R # all scan paths below are absolute
    # Resolve stale absolute links to the selected modeling masks without editing them.
    original_imread=cv2.imread
    def mask_read(path,*a,**k):
        return original_imread(str(track(path)),*a,**k)
    score.cv2=types.SimpleNamespace(imread=mask_read,IMREAD_GRAYSCALE=cv2.IMREAD_GRAYSCALE,
            distanceTransform=cv2.distanceTransform,DIST_L2=cv2.DIST_L2)
    for m in tuple(sys.modules.values()):
        f=getattr(m,'__file__',None)
        if f and Path(f).parent==S:track(f)
    mech=subset('stage5_pcc_v4_mechanism.py',
        ['new_tube','observed_input','formals','analytic_curve','analytic_truth','differences','gate'],
        dict(np=np,Rotation=Rotation,Prototype=syn.Prototype,sections=syn.sections,Axis=cl.Axis,
             roi_radius=cl.roi_radius,METRICS=('S_mm','D_mm','Q_mm')))
    project=subset('stage5_pcc_b2_projection_probe.py',['project'],dict(np=np)).project
    contract=read('configs/stage5_pcc_mechanism_e6_frozen_v4_20261207.json')
    cfg=contract['parameters']
    require(sha(track('configs/stage5_pcc_preregistration_20261207_v4.json'))==contract['preregistration_sha256'],'E6 preregistration sha256')
    for name,h in contract['code_sha256'].items():
        if Path(name).name in ('stage5_pcc_v4_centerline.py','stage5_pcc_synthetic.py','stage5_pcc_v4_mechanism.py'):
            require(sha(track(S/Path(name).name))==h,name)
    hist=rows(f'results/33A/{F}/coordinate/mechanism_results.csv')
    require(len(mech.formals(contract))==36,'E6 场景清单')
    old_diag=rows(f'results/31/{F}/{DIAG}/reference_endpoint_geometry_diagnostic.csv')
    gate_rows=[r for r in rows('results/46/20261210_stage7_external_eval_stats_v2/failure_attribution_per_sample.csv') if r['geometry']=='B2']
    for t,n in zip(['candidate','identity','metric_chord','same_source_arc'],[127,78,52,22]):
        require(sum(r['tier']==t for r in gate_rows)==n,t)
    fx={}
    for i,plant in enumerate(['CH','BBH','BFS'],1):
        folder=fold(37,i)/DIAG
        if i==2:
            require(read(folder/'status.json')['status']=='no_qualified_reference_endpoint_diagnostic',plant)
        else:
            for r in rows(folder/'diagnostic_errors.csv'):
                fx[(plant,r['date_from'],r['date_to'],r['persistent_internode_id']),r['branch'],r['method']]=r
    # Only BFS rows are used from the joint frozen eligibility roster.
    roster=[r for r in rows('reference/07/20261203_v3_4_3fold/eligible_pairs_detailed_v3_4.csv')
            if r['plant']=='BFS' and (r['metrology_chord_eligible']=='1' or r['same_source_arc_path_both_dates']=='1')]
    require(len(set(map(key,roster)))==len(roster)==26,'BFS 25+9−8')
    dates=sorted({r[k] for r in roster for k in ('date_from','date_to')})
    arc={(r['scan_id'][4:],r['edge_id']):r for r in rows('reference/05/第一阶段补齐_20261201/pgt_arc_path_qualification.csv') if r['scan_id'].startswith('BFS_')}
    truth={}
    for r in roster:
        if r['same_source_arc_path_both_dates']=='1':
            pair=[arc[r['date_'+k],r[v+'_edge_nodes']] for k,v in [('from','source'),('to','target')]]
            require(all(p['arc_reference_status']=='passes_same_source_path_screen' for p in pair),ident(r))
            truth[ident(r)]=float(pair[1]['path_length_recomputed_mm'])-float(pair[0]['path_length_recomputed_mm'])
    require(len(truth)==9,'BFS path')
    assoc=read(f'results/35/{BATCH}/fold_3/associations.json')['B2']
    require(assoc['profile']=='bfs_frozen','ITA profile')
    scans=read(assoc['candidates'])['scans']
    cache=read('configs/stage6_shared_cache_manifest_v3.json')['scans']
    inv={r['date']:r for r in rows('results/02/20261201_182014_ae571vez/scans.csv') if r['plant']=='BFS'}
    for d in dates:
        s=scans[d]
        for k in ('surface','calibration','poses','masks'):
            s[k]=str(resolve(s[k]))
            if k!='masks':track(s[k])
        views=[v for v in read(s['poses'])['images'] if v.get('split')=='modeling']
        for j in np.linspace(0,len(views)-1,min(10,len(views)),dtype=int):
            mask=Path(s['masks'])/(views[j]['image']+'.png')
            if mask.is_file():track(mask)
            elif mask.is_symlink():raise RuntimeError('请检查失效的单帧掩膜链接 '+str(mask))
        for k in ('graph','ply','annotations'):
            p=R/inv[d][k]
            require('BEEF_STEAK' in p.parts and p.name.startswith('BFS'),p)
            track(p)
        track(Path(s['input_directory'])/'sections.csv')
        require(s['board_plant_side_z_sign']==1,d+' board frame')
    for d in sorted({r[k] for r in roster if ident(r) in truth for k in ('date_from','date_to')}):
        item=cache['BFS_'+d]
        track(Path(scans[d]['surface']).with_name('surface_summary.json'))
        track(Path(item['metric'])/'initialization.npz')
        rf=sorted(resolve(item['gaussian_renders']).glob('*.npz'))
        require(rf,d+' missing B2 render')
        for p in rf:track(p);track(Path(item['metric'])/'training_views'/p.name)
    for tier,flag,expected in [('metric_chord','metrology_chord_eligible',25),('same_source_arc','same_source_arc_path_both_dates',9)]:
        ids={key(r) for r in roster if r[flag]=='1'}
        got={key(r) for r in gate_rows if r['plant']=='BFS' and r['tier']==tier and r['first_failure']=='surface_candidate'}
        require(len(ids)==expected and ids==got,'历史BFS分母键 '+tier)
    require(len({key(r) for r in gate_rows if r['tier']=='same_source_arc'})==22,'路径样本键')
    return {'python':sys.version,'executable':sys.executable,'numpy':np.__version__,'scipy':scipy.__version__,
            'cv2':cv2.__version__,'plyfile':version('plyfile'),'dates':dates,'files':len(tracked)}
def audit():
    log('A 核对固定分母与给定端点档案')
    table(A+'/historical_B2.csv',gate_rows)
    seen_pairs={}
    for r in old_diag:
        seen_pairs[('BFS',r['date_from'],r['date_to'],r['persistent_internode_id']),r['branch'],r['method']]=r
    book=[]; common=[]
    for r in gate_rows:
        if r['tier']!='same_source_arc':continue
        for b in ['B1','B2']:
            z=dict(id=ident(r),plant=r['plant'],branch=b,auto_first_failure_B2=r['first_failure'])
            for name,m in [('PCC','PCC'),('TreeQSM',TREE)]:
                x=(seen_pairs if r['plant']=='BFS' else fx).get((key(r),b,m))
                z[name]=x['status'] if x else 'not_run'
                z[name+'_reason']=x['reason'] if x else 'no_archived_endpoint_row'
                if x and x['status']=='full':
                    z[name+'_err']=float(x.get('signed_error_delta_S_mm') or x['error_delta_S_mm'])
                    if r['plant']=='BFS':
                        z['smooth']=x['smooth_same_source_path']
                        z['turn_deg']=max(float(x[k+'_max_local_turn_deg']) for k in ['from','to'])
            if b=='B2' and z['PCC']==z['TreeQSM']=='full' and r['plant']=='BFS':common.append(z)
            book.append(z)
    table(A+'/endpoint_22_by_branch.csv',book)
    require(len(common)==4 and len(book)==44,'共同窗口')
    res=[]
    for omit in [None,'rough']+[r['id'] for r in common]:
        g=[r for r in common if r['id']!=omit and (omit!='rough' or r['smooth']=='True')]
        res.append(dict(omit=omit or 'none',n=len(g),**{m:np.mean([abs(x[m+'_err']) for x in g]) for m in ('PCC','TreeQSM')}))
    table(A+'/paired_sensitivity.csv',res)
    return res[0]

def prepare(settings,shapes,seeds):
    return [mech.observed_input(*mech.new_tube(x,y,s),cfg)[:4] for x,y,s in zip(settings,shapes,seeds)]
def est(out):
    return out.get('delta',{}).get('S_mm')
def summary(rs,field='error'):
    a=np.array([x[field] for x in rs if x.get(field) is not None])
    return dict(n=len(a),mae=np.abs(a).mean() if len(a) else None,
                bias=a.mean() if len(a) else None,rmse=np.sqrt((a*a).mean()) if len(a) else None)
def ablate(inp,p):
    # One evaluation grid and the same local tips for every gated arm.
    lens=[v[0].length for v in inp]
    bands=[cl.endpoint_band(a,x,b,cfg['support']) for a,x,u,b in inp]
    grid=p['PCC'][0][0]
    def valid(s):return np.array([r['status']=='supported' for r in s],dtype=bool)
    common=[]
    for i,(a,x,u,b) in enumerate(inp):
        raw=p['independent_spline'][i]
        un=raw[1] if np.array_equal(raw[0],grid) else cl.section_profile(a,x,u,b,grid,cfg,False,bands[i])
        common.append((un,p['PCC'][i][1]))
    mask=np.logical_and.reduce([valid(v) for pair in common for v in pair])
    domain=(min(x[0] for x in bands),max(x[1] for x in bands))
    joint=cl.spans(grid,mask,lens,cfg,domain)
    run=max(joint['runs'],key=len)
    threshold=cfg['support']
    interval=[0.,1.]
    local_ok=False
    if not joint['full'] and len(run)>=threshold['minimum_local_stations']:
        interval=grid[run[[0,-1]]].tolist()
        width=interval[1]-interval[0]
        local_ok=width>=threshold['min_local_u_fraction'] and width*min(lens)>=threshold['minimum_local_span_mm']
    def fit(f,g,t):
        span=interval if t else [0.,1.]
        if t and not (joint['full'] or local_ok):return 'rejected',None,'joint_support',None
        daily=[]
        for i,(a,x,u,b) in enumerate(inp):
            if g:gr,s,step=grid,common[i][f],float(grid[0])
            else:gr,s,step=p['azimuth_balanced_only' if f else 'independent_spline'][i]
            ok=valid(s)
            if not t and not cl.spans(gr,ok,[lens[i]],cfg,bands[i])['full']:
                return 'rejected',None,'daily_full_required',None
            if t:
                nearest=np.argmin(abs(gr[:,None]-grid[None,:]),axis=1)
                ok &= mask[nearest]
            pos=np.flatnonzero(ok & (gr>span[0]) & (gr<span[1]))
            local=span!=[0.,1.]
            if len(pos)<2:return 'rejected',None,'insufficient_fit_points',None
            tips=a.points[[0,-1]]
            if local:
                tips=np.array([[v[k]['center_mm'] for k in run[[0,-1]]] for v in common[i]]).mean(0)
            width=span[1]-span[0]
            n=max(1,math.floor(width/(step*cfg['scale']['knot_spacing_station_multiplier'])))
            centers=np.array([s[j]['center_mm'] for j in pos])
            try:
                daily.append(cl.measure('PCC',(gr[pos]-span[0])/width,centers,tips,n,step/width,cfg)['S_mm'])
            except ValueError as exc:
                if str(exc)!='numerical_inconsistency':raise
                return 'rejected',None,str(exc),None
        return ('local_only' if local else 'full'),daily[1]-daily[0],'',span
    for bits in itertools.product((0,1),repeat=3):yield bits,fit(*bits)
def e6():
    comp=[]; results=[]
    archive={(r['scenario'],int(r['replicate_seed']),r['method']):r for r in hist}
    for j,task in enumerate(mech.formals(contract),1):
        name,seed=task['scenario'],task['replicate_seed']
        log(f'B {j}/36 {name} {seed}')
        inp=prepare(task['settings'],task['shapes'],task['day_seeds'])
        p,out=cl.evaluate_pair(inp,cfg)
        for method in ('PCC','independent_spline','azimuth_balanced_only'):
            r=mech.differences(method,out[method],task['settings'])
            r.update(scenario=name,replicate_seed=seed)
            old=archive[name,seed,method]
            ok=(r['status'],r['reason'])==(old['status'],old['reason'])
            for k in ('u0','u1','delta_S_mm','delta_D_mm','delta_Q_mm','local_delta_S_mm','local_delta_D_mm','local_delta_Q_mm'):
                if k in r or old.get(k):
                    ok=ok and k in r and bool(old.get(k)) and abs(float(old[k])-r[k])<=1e-6
            if method=='PCC':
                r['gate_pass']=mech.gate(r,cfg['synthesis']['formal_thresholds'],True)
                ok=ok and str(r['gate_pass'])==old['gate_pass']
            r['replayed']=ok
            comp.append(r)
        for bits,(status,delta,reason,span) in ablate(inp,p):
            error=rel=None
            stress=name in ('nonuniform_azimuth','nonuniform_axial_sampling','eccentric_shape_and_noise','extension_with_coarser_sampling')
            lim=cfg['synthesis']['formal_thresholds']
            if span is not None:
                target=(span[1]-span[0])*(task['settings'][1][0]-task['settings'][0][0])
                error=delta-target
                if abs(target)>1.e-7:rel=error/target
            tol=lim['stress_and_render_delta_S_mm' if stress else 'coordinate_delta_S_mm']
            results.append(dict(scenario=name,seed=seed,arm=''.join(map(str,bits)),status=status,reason=reason,
                    interval=span,delta=delta,error=error,relative_error=rel,abs_limit=tol,
                    within_S_limits=error is not None and abs(error)<=tol and (rel is None or abs(rel)<=lim['relative_extension_error'])))
    table(B+'/original_replay.csv',comp)
    require(all(r['replayed'] for r in comp),'E6 原始逐例回放不一致，禁止采用新消融')
    require(len(results)==288,'E6 count')
    table(B+'/factorial.csv',results)
    arms=sorted({x['arm'] for x in results})
    by={(r['scenario'],r['seed'],r['arm']):r for r in results}
    sums=[]; effects=[]
    for a in arms:
        rs=[r for r in results if r['arm']==a]
        for state in ['full','local_only','rejected']:
            ss=[r for r in rs if r['status']==state]
            sums.append(dict(arm=a,state=state,count=len(ss),N=36,within_S_limits=sum(r['within_S_limits'] for r in ss),**summary(ss)))
    for factor in ('F','G','T','FG','FT','GT','FGT'):
        for metric in ('full','any','success_full','paired_full_AE'):
            diffs=[]
            for task in mech.formals(contract):
                rr=[by[task['scenario'],task['replicate_seed'],a] for a in arms]
                if metric=='paired_full_AE' and any(x['status']!='full' for x in rr):continue
                vals=[{'full':x['status']=='full','any':x['status']!='rejected',
                    'success_full':x['status']=='full' and x['within_S_limits'],
                    'paired_full_AE':abs(x['error'] or 0)}[metric] for x in rr]
                diffs.append(sum(v*math.prod(2*int(a['FGT'.index(k)])-1 for k in factor) for a,v in zip(arms,vals))/4)
            effects.append(dict(factor=factor,metric=metric,n=len(diffs),contrast=np.mean(diffs) if diffs else None))
    table(B+'/arm_summary.csv',sums)
    table(B+'/paired_effects.csv',effects)
    comparisons=[]
    for task in mech.formals(contract):
        rr=[by[task['scenario'],task['replicate_seed'],a] for a in arms]
        for x,y in itertools.combinations(rr,2):
            if sum(u!=v for u,v in zip(x['arm'],y['arm']))!=1:continue
            same=x['status']!='rejected' and x['interval']==y['interval']
            comparisons.append(dict(scene=x['scenario'],seed=x['seed'],a=x['arm'],b=y['arm'],
                state_a=x['status'],state_b=y['status'],same_interval=same,
                difference_absolute_error=abs(y['error'])-abs(x['error']) if same else None))
    table(B+'/paired_intervals.csv',comparisons)
    return [r for r in effects if len(r['factor'])==1]
def G(i,x):
    if i==6:
        f=lambda y:math.erf((y-.5)/.18)
        return (f(x)-f(0))/(f(1)-f(0))
    return [x,x*x,x**3,max(0.,2*x-1),max(0.,4*x-3),2*x-x*x,0.,x-math.sin(4*math.pi*x)/(4*math.pi)][i]
def slip(L,rate,i,a,b):
    dl=L*rate
    mat=dl*(G(i,b)-G(i,a))
    geo=dl*(b-a)
    bias=geo-mat
    if i==0 or not rate or (a==0 and b==1):require(abs(bias)<1e-10,'slip identity')
    return dict(L=L,rate=rate,profile=i,a=a,b=b,material_delta=mat,geometric_delta=geo,slip=bias,
                start_shift=(L*a+dl*G(i,a))/(L+dl)-a,end_shift=(L*b+dl*G(i,b))/(L+dl)-b)
def growth():
    analytic=[slip(L,r,i,a,b) for L,r,i,(a,b) in itertools.product((20,50,100),(0,.02,.05,.1),range(8),
               [(0,1),(0,.5),(.5,1),(.2,.8),(.1,.4),(.6,.9)])]
    require(len(analytic)==576 and abs(slip(50,.1,3,0,.5)['slip']-2.5)<1e-9,'analytic')
    table(C+'/analytic.csv',analytic)
    pts=[]
    for j,(r,(kind,bend,twist),(zone,gaps),seed) in enumerate(itertools.product(
        (0,.05,.10),[('line',0.,0.),('arc',.52,0.),('helix',.52,.33)],
        [('full',[]),('base',[[.53,1.]]),('middle',[[0.,.19],[.81,1.]]),('tip',[[0.,.47]])],
        [90601,90602,90603]),1):
        log(f'C {j}/108 {kind} {zone} {r} {seed}')
        inp=prepare([(50.,bend,twist),(50*(1+r),bend,twist)],[{},dict(gaps=gaps)],[seed,seed+100])
        _,o=cl.evaluate_pair(inp,cfg)
        x=o['PCC']
        for i in [0,1,3,4]:
            z=dict(scene=j,kind=kind,zone=zone,seed=seed,rate=r,profile=i,status=x['status'],reason=x['reason'])
            if est(x) is not None:
                z.update(slip(50,r,i,*x['u_interval']))
                z.update(pred=est(x),fit=est(x)-z['geometric_delta'],total=est(x)-z['material_delta'])
                require(abs(z['total']-z['fit']-z['slip'])<1e-9,'decomposition')
            pts.append(z)
    require(len(pts)==432,'point cases')
    table(C+'/point_cases.csv',pts)
    grouped=[]
    for (i,state) in itertools.product([0,1,3,4],['full','local_only','rejected']):
        grp=[r for r in pts if r['status']==state and r['profile']==i]
        for field in ('fit','slip','total'):
            grouped.append(dict(profile=i,status=state,N=108,count=len(grp),component=field,**summary(grp,field)))
    table(C+'/summary.csv',grouped)
    return dict(analytic=576,independent_geometry_runs=108,rows=432,states=dict(Counter(r['status'] for r in pts if r['profile']==0)))

def semantic(d):
    """Daily semantic controls. No graph, cross-date IDs or interior reference path."""
    from scipy.spatial.transform import Rotation
    s=scans[d]
    data=np.loadtxt(track(R/inv[d]['annotations']),usecols=(0,1,2,6,7),ndmin=2)
    xyz=data[:,:3]*1000.
    cls,ins=data[:,3:].astype(int).T
    dest=reg.read_cloud(track(s['surface']))
    rot,t,quality=reg.register_rigid(xyz[xyz[:,2]>1.8],dest[dest[:,2]>1.8],initial=(np.eye(3),np.zeros(3)),threshold=2.8)
    ok=(quality['inlier_rmse_mm'] is not None and quality['inlier_rmse_mm']<=1.65 and
        min(quality['overlap_forward'],quality['overlap_reverse'])>=.58 and np.linalg.norm(t)<=14 and
        np.degrees(Rotation.from_matrix(rot).magnitude())<=30)
    if not ok and s['pose_ok'] and s['scale_ok']:
        rot,t,fb=score.silhouette_registration(xyz[xyz[:,2]>1.8],s,rot,t)
        ok=fb['status']=='multiview_fallback_pass'
        quality['fallback']=fb
    quality.update(usable=bool(ok),rotation=rot,translation=t)
    xyz=reg.transform(xyz,rot,t)
    stem=xyz[cls==7]
    def clusters(c):
        # Instance numbers are used only to group points within this date.
        return [xyz[(cls==c)&(ins==i)] for i in np.unique(ins[cls==c])]
    def make(q):
        candidates=[]
        if ok and len(stem)>3:
            zbin=np.floor(stem[:,2]).astype(int)
            centers=np.array([np.median(stem[zbin==k],axis=0) for k in np.unique(zbin)])
            tree=cl.cKDTree(centers)
            for cloud in clusters(9 if q==2 else 2):
                if len(cloud)<3:continue
                if q==2:
                    dist,idx=tree.query(cloud)
                    near=np.argsort(dist)[:max(3,int(.1*len(dist)))]
                    if np.median(dist[near])>6:continue
                    pt=np.median(centers[idx[near]],axis=0)
                    vec=np.median(cloud,axis=0)-pt
                else:
                    pt=np.median(cloud,axis=0)
                    if tree.query(pt)[0]>6:continue
                    stalk=xyz[cls==9]
                    adjacent=stalk[np.linalg.norm(stalk-pt,axis=1)<6]
                    vec=np.median(adjacent,axis=0)-pt if len(adjacent) else np.zeros(3)
                angle=float(np.degrees(np.arctan2(vec[1],vec[0]))%360) if np.linalg.norm(vec[:2])>.1 else None
                candidates.append((pt,angle))
        nodes=[]; edges=[]
        shuffle=np.random.default_rng(int(d.replace('-',''))+q).permutation(len(candidates))
        for i,(v,angle) in enumerate(sorted(candidates,key=lambda item:tuple(item[0][[2,0,1]]))):
            n=dict(id=f'n{d}_{shuffle[i]}',xyz=v.tolist(),height=float(v[2]),azimuth=angle,
                   confidence=.8,views=0,parent_node=nodes[-1]['id'] if nodes else '',axis_order=0,branch_id='main')
            if nodes:
                prev=nodes[-1]
                edges.append(dict(id=f'e{d}_{i}',lower=prev['id'],upper=n['id'],type='adjacent',
                    chord_mm=float(np.linalg.norm(v-prev['xyz'])),confidence=.8,azimuth=None,bridged_axis_sections=0))
            nodes.append(n)
        return seq.frames.with_bypass_candidates(dict(s,nodes=nodes,edges=edges))
    return quality,make(2),make(3)
def links_for(graph):
    valid=[]; result={'nodes':[],'edges':[]}
    for d in dates+[None]:
        if d is not None and graph[d]['nodes']:
            valid.append(d)
            continue
        if len(valid)>=2:
            z=seq.sequence(dict(dates=valid,scans={k:graph[k] for k in valid}),'ITA-Full')
            for field in result:result[field].extend(z[field])
        valid=[]
    return result
def new_axis(points,tips):
    # Q5 uses only the measured surface and two supplied endpoints.
    # Estimate cross-sectional centers in a tube around the endpoint chord.
    L=np.linalg.norm(tips[1]-tips[0])
    if L<.5:raise ValueError('short_axis')
    direction=(tips[1]-tips[0])/L
    offset=points-tips[0]
    pos=offset@direction
    keep=(pos>0)&(pos<L)&(np.linalg.norm(offset-pos[:,None]*direction,axis=1)<=4.5)
    pts=points[keep]
    pos=pos[keep]
    path=[tips[0]]
    for z in np.linspace(0,L,max(3,math.ceil(L/1.5)+1))[1:-1]:
        near=pts[abs(pos-z)<=.8]
        if len(near)<10:continue
        center=np.median(near,axis=0)
        center+=direction*(z-(center-tips[0])@direction)
        path.append(center)
    if len(path)<3:raise ValueError('insufficient_local_axis_support')
    path.append(tips[1])
    smooth=np.asarray(path)
    smooth[1:-1]=.25*smooth[:-2]+.5*smooth[1:-1]+.25*smooth[2:]
    return cl.Axis(smooth)
def crops_day(d,requests):
    s=scans[d]
    pts=reg.read_cloud(track(s['surface']))
    prior=np.array([[float(r[k]) for k in ('x','y','height_mm','radius_mm')]
        for r in rows(Path(s['input_directory'])/'sections.csv') if r['radius_mm'] and float(r['radius_mm'])>0])
    crops={}; reasons={}
    if not len(prior):return {},{k:'no_radius_profile' for k in requests}
    base=cl.Axis(s['stem'])
    t,groups=np.unique(base.locate(prior[:,:3])[0],return_inverse=True)
    radii=np.array([np.median(prior[groups==i,3]) for i in range(len(t))])
    for k,tips in requests.items():
        try:
            if np.any(tips[:,2]<=0):raise ValueError('board_side_invalid')
            if k[0]==5:
                axis=new_axis(pts,tips)
                q=np.linspace(0.,1.,33)
                rp=np.interp(base.locate(axis.curve(q))[0],t,radii)
                axis.radius_prior=lambda x,rp=rp,q=q:np.interp(x,q,rp)
            else:axis=base.internode(tips,(t,radii))
            radius=lambda x:cl.roi_radius(axis.radius_prior(x),cfg['support'])
            idx,u=axis.crop(pts,float(radius(np.linspace(0.,1.,33)).max()),radius)
            if len(idx)<3:raise ValueError('empty_surface_crop')
            crops[k]=(axis,pts[idx],u,np.zeros(len(idx),dtype=np.uint16))
        except ValueError as e:
            if str(e) not in ('board_side_invalid','invalid_axis','empty_surface_crop','short_axis','insufficient_local_axis_support'):raise
            reasons[k]=str(e)
    if not crops:return {},reasons
    item=cache['BFS_'+d]
    m=Path(item['metric'])
    alpha=read(Path(s['surface']).with_name('surface_summary.json'))['min_alpha']
    with np.load(track(m/'initialization.npz')) as f:origin=f['center_mm']
    allxyz=np.vstack([x[1] for x in crops.values()])-origin
    for render in sorted(resolve(item['gaussian_renders']).glob('*.npz')):
        train=track(m/'training_views'/render.name)
        with np.load(train) as f:view=f['view']
        cam=-view[:3,:3].T@view[:3,3]+origin
        hits=project(allxyz,np.zeros(3),train,track(render),alpha)[0]
        j=0
        for ax,x,_,bits in crops.values():
            v=cam-ax.points.mean(axis=0)
            sector=min(7,int((np.degrees(np.arctan2(v[1],v[0]))%360)/45))
            bits[hits[j:j+len(x)]]|=1<<sector
            j+=len(x)
    return crops,reasons
def bfs():
    log('D BFS 单日语义条件诊断')
    g={1:scans,2:{},3:{}}; quality={}
    for d in dates:
        log('D 单日 '+d)
        quality[d],g[2][d],g[3][d]=semantic(d)
    pred={q:links_for(g[q]) for q in [2,3]}
    save(D+'/semantic_candidates.json',dict(quality=quality,Q2=g[2],Q3=g[3],predictions=pred))
    save(D+'/semantic_seal.json',dict(sha256=sha(OUT/D/'semantic_candidates.json')))
    official={}; mp={}; meta={}
    for d in dates:
        log('D 评分配准 '+d)
        s=scans[d]
        o=score.official_day(s,track(R/inv[d]['graph']),track(R/inv[d]['ply']))
        official[d]=o
        meta[d]=o['info']
        mp[1,d]=o['maps'][2.5]
        for q in (2,3):
            nodes=g[q][d]['nodes']
            support=None
            if nodes and o['info']['status']=='multiview_fallback_pass':
                support=score.multiview_pair_support(o['reference_nodes'],nodes,s)
            mp[q,d]=score.daily_assignment(o['reference_nodes'],nodes,2.5,support) if o['info']['usable'] else {}
    save(D+'/registration.json',meta)
    save(D+'/assignments.json',{f'Q{q}_{d}':v for (q,d),v in mp.items()})
    out=[]; tasks=defaultdict(dict)
    baseline={(ident(r),r['tier']):r for r in gate_rows if r['plant']=='BFS' and r['tier'] in ('metric_chord','same_source_arc')}
    for q,r in itertools.product(range(6),roster):
        uid=ident(r)
        dd=[r['date_from'],r['date_to']]
        ee=[r['source_edge_nodes'].split('-'),r['target_edge_nodes'].split('-')]
        status=''; tips=[]; edges=[]
        if q>0:
            if q in (2,3) and any(not quality[d]['usable'] for d in dd):
                status='L1_semantic_registration'
            for d,(lo,hi) in zip(dd,ee):
                if status:break
                ref=official[d]['reference_nodes']
                if not official[d]['info']['usable'] or not {lo,hi}<=set(ref):
                    status='L1_reference_unavailable'; break
                if q>=4:
                    tips.append(np.array([ref[lo],ref[hi]]))
                else:
                    maps=mp[q,d]
                    if lo not in maps or hi not in maps:
                        status='L3_unassigned';break
                    edge=score.lookup(g[q][d],maps,lo,hi)
                    if q!=1 and not edge:
                        status='L3_no_direct_edge';break
                    xyz={n['id']:n['xyz'] for n in g[q][d]['nodes']}
                    tips.append(np.array([xyz[maps[i][0]] for i in [lo,hi]]))
                    edges.append(edge.get('id',''))
            if not status and q in (2,3):
                def matched(kind,x,y):
                    return any((a['date_from'],a['date_to'])==tuple(dd) and a['status']=='matched'
                               and a['source_'+kind]==x and a['target_'+kind]==y for a in pred[q][kind+'s'])
                if not matched('edge',*edges) or not all(matched('node',mp[q,dd[0]][a][0],mp[q,dd[1]][b][0]) for a,b in zip(*ee)):
                    status='L4_ITA'
        for tier,ok in [('metric_chord',r['metrology_chord_eligible']=='1'),('same_source_arc',uid in truth)]:
            if not ok:continue
            b=baseline[uid,tier]
            require(b['first_failure']=='surface_candidate',uid+' historic stage changed')
            row=dict(q=q,id=uid,tier=tier,status=status if q else 'L3_'+b['archived_stage6_failure'],
                     automatic=(q==0),reference=float(r['delta_chord_mm']) if tier=='metric_chord' else truth[uid])
            out.append(row)
            if row['status']:continue
            row['tips']=[p.tolist() for p in tips]
            if tier=='metric_chord':
                row['pred']=float(np.linalg.norm(tips[1][1]-tips[1][0])-np.linalg.norm(tips[0][1]-tips[0][0]))
            else:
                for d,p in zip(dd,tips):tasks[d][q,uid]=p
    mats={}; failures={}
    for d,jobs in sorted(tasks.items()):
        log('D PCC 表面与相机支持 '+d)
        a,b=crops_day(d,jobs)
        for k,v in a.items():mats[k,d]=v
        for k,v in b.items():failures[k,d]=v
    for r in out:
        if r['status']:continue
        if r['tier']=='same_source_arc':
            k=r['q'],r['id']
            dates2=r['id'].split('|')[1:3]
            reasons=[f'{d} {failures[k,d]}' for d in dates2 if (k,d) in failures]
            if reasons:
                r.update(status='L5_crop',reason=' | '.join(reasons));continue
            _,methods=cl.evaluate_pair([mats[k,d] for d in dates2],cfg)
            z=methods['PCC']
            r.update(reason=z['reason'],interval=z.get('u_interval'),support=z.get('support_fraction'),pcc_status=z['status'])
            if z['status']!='full':
                r.update(status='L5_'+z['status'],local_only_delta=est(z));continue
            r['pred']=est(z)
        r['error']=r['pred']-r['reference']
        r['status']='success' if abs(r['error'])<=2.5 else 'L6_error'
    table(D+'/BFS_Q0_Q5.csv',out)
    stats=[];change=[]
    for tier,n in [('metric_chord',25),('same_source_arc',9)]:
        for q in range(6):
            gq=[r for r in out if r['q']==q and r['tier']==tier]
            require(len(gq)==n and len({r['id'] for r in gq})==n,(tier,q))
            z=dict(q=q,tier=tier,N=n,success=sum(r['status']=='success' for r in gq),**summary(gq))
            at=n
            for i in range(1,7):
                lost=sum(r['status'].startswith('L'+str(i)+'_') for r in gq)
                z[f'L{i}']=lost
                z[f'CFR{i}']=lost/at if at else None
                at-=lost
            require(at==z['success'],'denominator')
            stats.append(z)
        for r in roster:
            group=[x for x in out if x['id']==ident(r) and x['tier']==tier]
            if group:change.append(dict(id=ident(r),tier=tier,**{'Q'+str(x['q']):x['status'] for x in group}))
    table(D+'/transitions.csv',change)
    table(D+'/waterfall.csv',stats)
    replay=[]
    for x in out:
        if x['q']!=4 or x['tier']!='same_source_arc':continue
        old=fx.get((tuple(x['id'].split('|')),'B2','PCC'))
        if not old:continue
        same=old['status']==x.get('pcc_status','rejected')
        if old['status']=='full':same=same and abs(float(old['delta_S_mm'])-x['pred'])<=1.e-5
        else:same=same and old['reason'] in x.get('reason','')
        replay.append(dict(id=x['id'],old=old['status'],new=x['status'],agree=same))
    table(D+'/Q4_replay.csv',replay)
    require(len(replay)==8 and all(x['agree'] for x in replay),'BFS 原八对回放不一致，仅保留诊断，禁止采纳')
    return stats

protocol="""# COMPAG P1 开发诊断
A 仅汇总既往评分。not_run 标识缺少历史记录，不计为算法拒测。BFS 开发与两株历史留出分列。
B 原始三种样条逐例复现，随后按 F 方位加权、G 共用采样间隔与结点、T 共用支持三态门控排列 000 至 111。
T 开启时固定两期两种权重均通过的共同网格，局部边界取两种中心均值。原生网格按最近共同站位映射。
T 关闭时只接收各日均满足全长标准的结果。消融 111 与原始 PCC 分报。效应为正负编码两组均值差。
C G0 至 G7 依次为均匀、线性递增、二次递增、基部一半固定、基部四分之三固定、线性递减、中部高斯、双峰。
108 组几何各配四种材料映射。几何区间按输出 u 定义，fit 含坐标定位误差，非材料跟踪。不得把 432 行当独立重复。
D Q0 历史自动，Q1 自动节点加参考身份和邻接，Q2 当日 STEM 与 STALK 实例，Q3 当日 JUNC 实例，
Q4 给定端点与身份，Q5 同 Q4 以 B2 表面截面重估局部轴。Q2、Q3 分别使用 ITA-Full。
固定 BFS 弦长 25 对、同源路径 9 对，节点容差与误差阈值均为 2.5 mm。Q4/Q5 弦长由给定端点确定，仅校验。
条件辅助各臂不是嵌套实验，不能归因为物理遮挡或计入自动成绩。空分母留空。工程失败独立记录。
仅同源参考，不能证明独立三维精度。禁止启动留出株实验、训练或论文修改。
"""
def report(ans,errors):
    lines=['# P1 执行记录','',protocol,'','## 状态']
    for k,v in ans.items():
        lines.append(f'\n### {k}\n\n```json\n'+dump(v)+'\n```')
    if errors:lines.append('未验收项目，保留错误与中间产物，禁止作为完整结果使用。\n'+dump(errors))
    if 'D' in ans:
        dd={(r['q'],r['tier']):r for r in ans['D']}
        c=lambda q:dd[q,'metric_chord']
        a=lambda q:dd[q,'same_source_arc']
        lines+=['','## 后续判断',
            '语义辅助出现弦长全检通过，可考虑单独验证学习前端。' if max(c(2)['success'],c(3)['success']) else '语义辅助尚无弦长全检通过，不直接扩大训练。',
            'ITA 存在可诊断的关联失败，先按样本检查。' if c(2)['L4']+c(3)['L4'] else '缺少进一步调整 ITA 的证据。',
            '局部轴可增加完整读数，先核查新增窗口误差。' if a(5)['n']>a(4)['n'] else '局部轴未增加完整读数，暂停扩展。',
            'PCC 仅据共同样本与覆盖率判断。B2 内部损失仍需先统一截面分母。留出验证暂缓。']
    write('09_reports/report.md','\n'.join(lines))
def main():
    global OUT
    ap=argparse.ArgumentParser(description=__doc__)
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--check',action='store_true',help='默认，只读预检')
    group.add_argument('--run',action='store_true',help='新建隔离目录并执行')
    ap.add_argument('--only',choices=list('ABCD'),help='只执行一项，仍会检查完整输入')
    args=ap.parse_args()
    require(sys.version_info>=(3,11),'Python >= 3.11')
    require(E.resolve()==E and P.resolve()==P and not P.is_symlink(),'工作区指向异常')
    sys.addaudithook(protect)
    if args.run:
        import fcntl
        lock=os.open(str(Path(__file__).resolve()),os.O_RDONLY)
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('已有一个 P1 进程，请勿重复启动')
        OUT=P/(datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'_P1_evidence_and_feasibility')
        require(not OUT.exists(),'已有同名路径')
        OUT.mkdir(parents=True,exist_ok=False)
        for k in ['00_protocol','01_scripts','02_configs','03_manifests',A,B,C,D,'08_statistics','09_reports','10_logs','11_acceptance']:
            (OUT/k).mkdir()
        log(str(OUT))
        os.chdir(OUT)
        for k in ['TMPDIR','XDG_CACHE_HOME','MPLCONFIGDIR','OPENCV_TEMP_PATH']:os.environ[k]=str(OUT/'10_logs')
        write('01_scripts/p1.py',Path(__file__).read_text(encoding='utf-8'))
        write('00_protocol/protocol.md',protocol)
    if OUT:log('正在校验依赖并计算输入 SHA-256，请勿重复启动')
    try:env=load_assets()
    except Exception:
        if OUT:
            write('10_logs/preflight_error.txt',traceback.format_exc())
            save('11_acceptance/status.json',dict(status='PREFLIGHT_FAILED'))
        raise
    if not args.run:
        log('CHECK_OK 仅检查依赖、冻结配置、历史表头与输入路径。未执行实验。')
        print(dump(env));return 0
    save('02_configs/environment.json',env)
    save('02_configs/frozen.json',contract)
    before={str(p):h for p,h in seen.items()}
    save('03_manifests/inputs.json',before)
    save('03_manifests/links.json',links)
    save('00_protocol/lock.json',dict(only=args.only,sha256={str(p.relative_to(OUT)):sha(p) for p in OUT.glob('*/*') if p.is_file() and p.suffix!='.log'}))
    ans={}; errors={}
    try:
        for k,fn in zip('ABCD',(audit,e6,growth,bfs)):
            if args.only and k!=args.only:continue
            try:
                ans[k]=fn()
                save('08_statistics/'+k+'.json',ans[k])
                log(k+' 完成')
            except Exception:
                errors[k]=traceback.format_exc()
                write('10_logs/'+k+'_failure.txt',errors[k])
                log(k+' 未通过 '+errors[k].splitlines()[-1])
                if k in ('A','B'):break
    except KeyboardInterrupt:
        errors['interrupt']='用户中断'
    finally:
        log('检查输入完整性')
        changed=[str(p) for p,h in seen.items() if not p.is_file() or sha(p)!=h or
                (p.stat().st_size,p.stat().st_mtime_ns,p.stat().st_ino)!=tracked[p]]
        changed.extend(k for k,v in links.items() if not os.path.islink(k) or os.readlink(k)!=v)
        save('11_acceptance/protection.json',dict(files=len(seen),changed=changed))
        if changed:errors['protection']=changed
    report(ans,errors)
    ok=not errors and set(ans)==set(args.only or 'ABCD')
    tag=('PART_OK' if args.only else 'P1_OK') if ok else 'FAILED'
    log(tag+' '+str(OUT/'09_reports/report.md'))
    save('11_acceptance/status.json',dict(status=tag,completed=list(ans),errors=errors,seconds=time.monotonic()-start,
        files={str(p.relative_to(OUT)):sha(p) for p in OUT.glob('*/*') if p.is_file()}))
    return 0 if ok else 1
if __name__=='__main__':raise SystemExit(main())

