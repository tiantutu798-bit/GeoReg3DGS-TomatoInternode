#!/usr/bin/env python3
"""Terminal-only, single process coordinator. Explicit invocation is required."""
import sys,os,time,fcntl,resource
from pathlib import Path
sys.dont_write_bytecode=True
sys.path.insert(0,str(Path(__file__).resolve().parent))
from common import *
import common,p2,learning,scoring
def code():
    inputs=read(K/'lock.json')
    checkhash(K,inputs['kit'])
    checkhash(S,inputs['sources'])
    require(sha(A.parent/'archive.json')==inputs['archive'],'归档索引变化')
    return sha(K/'lock.json')
def health():
    z=read(A/'11_acceptance/status.json')
    require(z['status']=='P1_OK' and not z['errors'],'P1 验收异常')
    checkhash(A.parent,read(A.parent/'archive.json')['files'])
    checkhash(A,z['files'])
    checkhash(A,read(A/'00_protocol/lock.json')['sha256'])
    checkhash(A,read(''+str(A/'03_manifests/inputs.json')))
    require(len(rows(A/'05_pcc_fair_ablation/factorial.csv'))==288,'E6')
    require(len(rows(A/'06_nonuniform_growth/point_cases.csv'))==432,'P1 C')
    require(len(rows(A/'07_bfs_recoverability/BFS_Q0_Q5.csv'))==204,'P1 D')
    print('P1 已验收，原批次直接复用',flush=True)
def checks():
    code();health()
    for p in [GS,RF,scoring.tq.RUNTIME/'bin/octave-cli',scoring.tq.STATS,Path('/usr/bin/sandbox-exec')]:
        require(p.exists(),p)
    p2.prepare_sources()
    gs=scans('BFS')
    for d in DAYS:
        s=scanpaths(gs[d]);m=cache['BFS_'+d]
        for field in ['B1','B2','metric','poses','calibration','mvs','gaussian_renders']:resolve(m[field])
        require(len(s['stem'])>=2 and s['board_plant_side_z_sign']==1,d)
        f=resolve(m['metric'])
        require((f/'initialization.npz').is_file() and any((f/'training_views').glob('*.npz')),d)
        require(any(resolve(m['mvs']).glob('depth*.dmap')),d)
        require(any(resolve(m['gaussian_renders']).glob('*.npz')),d)
        require({'view_indices','view_weights'}<=set(PlyData.read(resolve(m['B1']))['vertex'].data.dtype.names),d+' B1 views')
    for exe,test in [(GS,"import torch; from gsplat import rasterization,rasterization_2dgs; assert torch.backends.mps.is_available();print('MPS',torch.__version__)"),
                     (RF,"from sklearn.ensemble import ExtraTreesClassifier; import sklearn;print('sklearn',sklearn.__version__)")]:
        subprocess.run([exe,'-I','-B','-c',test],check=True,timeout=150)
    scoring.tq.verify(cfg['treeqsm'])
    require(shutil.disk_usage(P).free>15*1024**3,'空闲磁盘不足 15 GiB')
    print('CHECK_OK | No training or held-out scoring |',code()[:12],flush=True)
def policy(task,root):
    q=lambda p:json.dumps(str(p),ensure_ascii=False)
    def sub(x):return '(subpath '+q(x)+')'
    lines=['(version 1)','(allow default)','(deny network*)',
         '(deny file-write* (require-all '+sub(R)+' (require-not '+sub(root)+')))',
         '(deny file-write* '+sub(scoring.tq.REPO)+')']
    if task in ('P2','P3','predict'):
        deny=[E/'reports',E/'results/37'/BS/'unblinded',E/'results/35'/BS/'unblinded']
        if task=='predict':
            deny.extend([R/'TomatoPGT数据集',E/'reference',E/'results/02',A/'04_historical_audit',
                         A/'07_bfs_recoverability',E/'results/46'])
        else:
            top=R/'TomatoPGT数据集/Mendeley'
            for folder in top.glob('*/TomatoPGT_v1.0'):
                deny.extend([folder/'Celebrity_Hybrid',folder/'BIG_BOY_HYBRID'])
            deny.extend([E/f'results/35/{BS}/fold_{i}' for i in [1,2]])
        lines+=['(deny file-read-data '+sub(z)+')' for z in deny]
    return '\n'.join(lines)
def validate_stage(path):
    checked(path)
    require(read(path/'stage.json')['code']==code(),'版本不同')
    checkhash(Path('/'),read(path/'inputs.json'))
def do_worker(task,folder,dep):
    # The coordinator supplies the new destination and the previous sealed stage only.
    require(os.environ.get('COMPAG_WORKER')==str(folder) and folder.is_relative_to(P/'runs'),'只允许由协调器调用')
    launch(folder)
    begin=time.monotonic()
    try:
        save(folder/'stage.json',dict(stage=task,code=code(),dependency=dep,start=stamp(),python=sys.version))
        if task=='P2':p2.execute(folder)
        elif task=='P3':
            learning.dev(folder)
            scoring.judge(folder)
        elif task=='predict':
            decision=read(dep/'decision.json')
            src=track(dep/'training.npz')
            require(sha(src)==decision['training_sha256'],'BFS 训练输入变化')
            save(folder/'locked_method.json',decision)
            if decision['advance_auto']:
                for plant in ['CH','BBH']:
                    print('P4 仅预测',plant,flush=True)
                    learning.transfer(folder/plant,plant,src,decision['arm'])
        elif task=='score':
            checked(dep)
            decision=read(dep/'locked_method.json')
            scoring.tq.verify(cfg['treeqsm'])
            scoring.tq.INSTALL=folder/'octave_private'
            for sub in ['config','cache']:(scoring.tq.INSTALL/sub).mkdir(parents=True)
            auto=[];endpoint=[]
            for plant in ['CH','BBH']:
                print('P4 评分',plant,flush=True)
                rec=scoring.rows_for(plant);g,labs=scoring.refs(plant,rec)
                dst=folder/plant
                save(dst/'registration.json',{d:x['info'] if x else None for d,x in labs.items()})
                if decision['advance_auto']:
                    # Read a verified local copy of prediction artifacts, never write to the prediction tree.
                    shutil.copytree(dep/plant/'sealed',dst/'sealed')
                    auto.extend(scoring.evaluate_auto(dst,plant,rec,g,labs))
                endpoint.extend(scoring.endpoints(dst,plant,rec,g,labs))
            require(len(endpoint)==13,'留出路径未闭合')
            scoring.report_transfer(folder,endpoint,auto)
            checked(dep)
        else:raise ValueError(task)
        finish(folder)
        save(folder/'ok.json',dict(status='complete',seconds=time.monotonic()-begin,
                   own_peak_rss=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                   children_peak_rss=resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss))
        seal(folder)
    except BaseException:
        put(folder/'error.txt',traceback.format_exc());raise
def stage(task,dep=None):
    name='P4' if task in ['predict','score'] else task
    root=P/'runs'/name/code()[:16]
    root.mkdir(parents=True,exist_ok=True)
    marker=root/(task+'_complete.json')
    if marker.is_file():
        receipt=read(marker)
        path=Path(receipt['path'])
        require(sha(path/'seal.json')==receipt['sha256'],marker)
        validate_stage(path)
        print('复用已验收阶段',path,flush=True)
        return path
    if task=='score':
        validate_stage(dep)
        lock=P/'runs/P4/scoring_lock.json'
        if lock.exists():
            raise RuntimeError('已有留出评分启动记录，禁止再次评分。请检查原回执 '+str(lock))
    folder=root/(task+'_'+stamp())
    folder.mkdir()
    print('RUN',task,folder,flush=True)
    temp=root/(folder.name+'_runtime')
    temp.mkdir()
    env=dict(os.environ,COMPAG_WORKER=str(folder),TMPDIR=str(temp),MPLCONFIGDIR=str(temp),
         XDG_CACHE_HOME=str(temp),XDG_CONFIG_HOME=str(temp),OCTAVE_HISTFILE='/dev/null',
         PYTORCH_ENABLE_MPS_FALLBACK='1',GIT_OPTIONAL_LOCKS='0',PYTHONDONTWRITEBYTECODE='1')
    args=['/usr/bin/sandbox-exec','-p',policy(task,root),str(PY),'-I','-B','-u',str(K/'runner.py'),'worker',task,str(folder),str(dep or '')]
    if task=='score':
        save(lock,dict(attempt=folder,predictions=dep,seal=sha(dep/'seal.json'),version=code()))
    with (root/(folder.name+'.log')).open('xb') as f:
        proc=subprocess.Popen(args,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,cwd=temp)
        for line in proc.stdout:
            f.write(line);f.flush();print(line.decode(errors='replace').rstrip(),flush=True)
        rc=proc.wait()
    require(rc==0,'阶段失败，查看 '+str(folder)+' 及同名日志')
    validate_stage(folder)
    save(marker,dict(path=folder,sha256=sha(folder/'seal.json')))
    print('验收完成',task,folder,flush=True)
    return folder
def main():
    cmd=sys.argv[1] if len(sys.argv)>1 else 'check'
    if cmd=='worker':
        return do_worker(sys.argv[2],Path(sys.argv[3]),Path(sys.argv[4]) if sys.argv[4] else None)
    require(cmd in ('check','p2','p3','p4','all','dev','status'),'check | p2 | p3 | p4 | dev | all | status')
    if cmd=='status':
        for f in sorted((P/'runs').glob('*/*/*_complete.json')):print(f.name,read(f)['path'])
        for f in sorted((P/'runs').glob('*/*/*/error.txt')):print('历史异常',f)
        return
    with (K/'runner.py').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        checks()
        if cmd in ('p2','dev','all'):stage('P2')
        if cmd in ('p3','dev','all','p4'):development=stage('P3')
        if cmd in ('all','p4'):
            pred=stage('predict',development)
            stage('score',pred)
        if cmd!='check':print('COMPAG_OK',cmd,flush=True)
if __name__=='__main__':main()

