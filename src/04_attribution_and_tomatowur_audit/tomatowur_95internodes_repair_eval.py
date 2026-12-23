"""Retrospective correction of TomatoWUR E5a. All inputs read-only, results local."""
import csv, json, io, sys, os, fcntl, math, hashlib, time, traceback, itertools, zipfile, argparse, importlib
from collections import Counter
from pathlib import Path
from datetime import datetime
import numpy as np
import scipy, cv2

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
EXP = ROOT / '实验阶段文件夹/实验'
SRC = EXP / 'scripts'
sys.path.insert(0, str(SRC))
import stage7_v2_geometry as geo
import stage7_v2_e5a as previous
import stage5_pcc_v4_treeqsm_adapter as tree
import stage5_pcc_v4_centerline as cl
from stage7_e5a_wur import metrics
from stage7_v2_execution import PROTOCOL, FROZEN
proj = importlib.import_module('03_wur_endpoint_review')
cv2.setNumThreads(1)

ARCHIVE = ROOT/'TomatoWUR数据集/TomatoWUR.zip'
PILOT = ROOT/'V5.3_离轴定位小试'
AUTHOR = PILOT/'wur_author_verified.csv'
OLD = previous.BOOK/'wur_eligibility_and_manual_lengths.csv'
CLEAN = previous.CLEAN
CFG = json.loads(FROZEN.read_text())
SPEC = json.loads(PROTOCOL.read_text())['E5a']
METHODS = SPEC['methods']
PCC = 'PC_PCC_SingleDate'
CHORD = 'Attachment_Chord_D'
PATH = 'Published_Skeleton_Path'
LINE = ['PCC_line_adaptive','PCC_line_fixed_scale']
SMALL = ['Harvest_01_PotNr_145_1_14','Harvest_01_PotNr_293_104_122']
def require(ok, msg):
    if not ok: raise RuntimeError(msg)
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
def encode(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, sort_keys=True, indent=2,
                      default=lambda x:x.tolist()).encode()
def atomic(p, data):
    p.parent.mkdir(exist_ok=True,parents=True)
    tmp=p.with_name('.'+p.name+'.part')
    with tmp.open('wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp,p)
def save(p,data): atomic(p,encode(data))
def read(p): return json.loads(p.read_text())
def rows(p):
    with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
def table(p,arr):
    require(len(arr)>0,'空结果 '+str(p))
    buf=io.StringIO(newline='')
    w=csv.DictWriter(buf,fieldnames=list(dict.fromkeys(k for r in arr for k in r)))
    w.writeheader()
    w.writerows(arr)
    atomic(p,buf.getvalue().encode('utf-8-sig'))
def stamp(): return datetime.now().astimezone().isoformat(timespec='seconds')
def log(s):
    line=f'[{stamp()}] {s}'
    print(line,flush=True)
    with (OUT/'run.log').open('a') as f:f.write(line+'\n')
def manifest():
    require(sha(FROZEN)==SPEC['pcc_geometry_settings_sha256'],'原几何参数摘要不一致')
    require(len(METHODS)==7 and set(METHODS)=={'WUR_Edge_Chord',CHORD,PATH,*previous.SINGLE.values()},'七法不一致')
    tree.verify(CFG['treeqsm'])
    require((tree.RUNTIME/'bin/octave-cli').is_file() and tree.STATS.is_dir(),'缺少原 Octave 运行时或统计模块')
    files=[HERE/'repair.py',HERE/'run.command',PROTOCOL,FROZEN,AUTHOR,OLD,PILOT/'wur_comparison.csv',CLEAN/'manifest.csv']
    files += [SRC/(f+'.py') for f in ['stage7_v2_geometry','stage7_v2_e5a','stage7_e5a_wur',
            'stage5_pcc_v4_treeqsm_adapter','stage5_pcc_v4_centerline','03_wur_endpoint_review']]
    files += [CLEAN/(r['plant_id']+'.npy') for r in rows(CLEAN/'manifest.csv')]
    with zipfile.ZipFile(ARCHIVE) as z:
        index=[(t.filename,t.CRC,t.file_size) for t in z.infolist()]
    return dict(version=1,mode=MODE,methods=METHODS,secondary=LINE,reference_count=95,
                historical_split='47 kept + 48 added',tree_commit=CFG['treeqsm']['commit'],
                python=sys.version,numpy=np.__version__,scipy=scipy.__version__,opencv=cv2.__version__,
                archive_index_sha256=hashlib.sha256(encode(index)).hexdigest(),
                source_sha256={str(p.relative_to(ROOT)):sha(p) for p in files})
def image(data,width,height):
    pix=cv2.imdecode(np.frombuffer(data,np.uint8),cv2.IMREAD_COLOR)
    require(pix is not None and pix.shape==(height,width,3),'图像解码或尺寸异常')
    return pix[:,:,::-1]
proj.rgb_image=image
def check_cloud(z,member,plant,n):
    cache=np.load(CLEAN/(plant+'.npy'),mmap_mode='r',allow_pickle=False)
    require(cache.shape==(n,3),plant+' 点数异常')
    start=0
    with z.open(member) as f:
        header=f.readline().decode('utf-8-sig').strip().split(',')
        cols=[header.index(k) for k in 'xyz']
        while block:=f.readlines(4*1024*1024):
            xyz=np.loadtxt(block,usecols=cols,delimiter=',',ndmin=2)*1000.
            require(np.isfinite(xyz).all() and np.array_equal(cache[start:start+len(xyz)],xyz),plant+' 点云坐标或单位不一致')
            start+=len(xyz)
    require(start==n,plant+' 点云行数不一致')
def build():
    ref,geo_rows,projections=[],[],[]
    known={(r['plant'],int(r['to_id'])):r for r in rows(AUTHOR)}
    old={(r['plant_id'],int(r['node_id'])):r for r in rows(OLD)}
    require(len(known)==len(old)==95,'旧台账或作者核验记录数量异常')
    plants=rows(CLEAN/'manifest.csv')
    require(len(plants)==len(set(r['plant_id'] for r in plants))==14,'植株清单不符')
    with zipfile.ZipFile(ARCHIVE) as z:
        cams=[json.loads(z.read(f'TomatoWUR/camera_poses/{i}.json')) for i in range(15)]
        for index,item in enumerate(plants,1):
            plant=item['plant_id']
            src=next(r for (pid,_),r in old.items() if pid==plant)
            for tag in ['skeleton','cloud']:
                require(f"{z.getinfo(src[tag+'_member']).CRC:08x}"==src[tag+'_crc32'],plant+' 原始文件 CRC 不符')
            with z.open(src['skeleton_member']) as f:
                data=[(i,r) for i,r in enumerate(csv.DictReader(io.TextIOWrapper(f,encoding='utf-8-sig')),2) if r['x_skeleton']]
            raw=[r for i,r in data]
            xyz=np.array([[float(r[k+'_skeleton']) for k in 'xyz'] for r in raw])
            vids=[int(float(r['vid'])) for r in raw]
            require(vids[0]==0 and sorted(vids)==list(range(len(raw))) and np.isfinite(xyz).all(),plant+' 非连续或异常坐标')
            parent={v:int(float(r['parentid'])) for v,r in zip(vids[1:],raw[1:])}
            kind={v:r['edgetype'] for v,r in zip(vids[1:],raw[1:])}
            require(set(kind.values())=={'+','<'} and set(parent.values())<=set(vids),plant+' 边类型异常')
            ancestors={}
            for v in vids:
                chain=[v]
                while chain[-1]!=0:
                    q=parent[chain[-1]]
                    require(q not in chain,plant+' 骨架环路')
                    chain.append(q)
                ancestors[v]=chain
            axis={v for v,line in ancestors.items() if all(kind[k]=='<' for k in line[:-1])}
            attach={parent[v] for v in kind if kind[v]=='+' and parent[v] in axis}
            ids=sorted(attach)
            # Raw row i, not the edge-table vid on row i, owns both xyz[i] and gt[i].
            pairs=[]
            for b,(line,r) in enumerate(data):
                value=float(r['gt_int_length'] or 'nan')*1000.
                if not np.isfinite(value) or value<=0:continue
                require(b in attach,plant+' 手工读数不在主轴分叉点')
                a=next(k for k in ancestors[b][1:] if k in attach)
                indices=ancestors[b][:ancestors[b].index(a)+1][::-1]
                path=xyz[indices]*1000.
                key=f'{plant}_{a}_{b}'
                check=known[plant,b]
                hist=old[plant,vids[b]]
                decision='kept' if hist['eligible']=='1' else 'added'
                require(int(check['from_id'])==a and check['decision']==decision and
                        abs(float(check['manual_mm'])-value)<1e-7 and
                        abs(float(hist['manual_length_mm'])-value)<1e-7 and
                        abs(float(check['chord_mm'])-math.dist(path[0],path[-1]))<1e-7,key+' 与上次作者源码核验不符')
                if decision=='kept':
                    require(vids[b]==b and int(hist['previous_attachment_node'])==a,key+' 旧资格不一致')
                pairs.append((a,b,key))
                ref.append(dict(case=key,plant_id=plant,lower_node_id=a,node_id=b,manual_length_mm=value,
                         group=decision,old_vid=vids[b],source_line=line,previous_status=hist['status'],
                         edge_count=len(indices)-1,endpoint_convention='main_axis_adjacent_attachments'))
                geo_rows.append(dict(case=key,plant_id=plant,a=a,b=b,path_mm=path.tolist(),node_chain=indices))
            # Camera evidence is diagnostic only and never used as a selection filter.
            masks={}
            for k,cam in enumerate(cams):
                result=proj.projection_check(plant,xyz[ids],k,cam,z)
                for v,(u,y,depth,inside,hit) in zip(ids,result):
                    masks[v,k]=(inside,hit)
                    projections.append(dict(plant_id=plant,node_id=v,camera=k,x_px=u,y_px=y,depth_m=depth,in_frame=inside,near_silhouette=hit))
            for r in ref[-len(pairs):]:
                a,b=r['lower_node_id'],r['node_id']
                r['views_both_in_frame']=sum(masks[a,k][0]*masks[b,k][0] for k in range(15))
                r['views_both_near_silhouette']=sum(masks[a,k][1]*masks[b,k][1] for k in range(15))
            check_cloud(z,src['cloud_member'],plant,int(item['input_points']))
            log(f'输入复核 {index}/14  {plant}  {len(pairs)} 条，原始点云及 15 个视角已检查')
    require(len(ref)==len(set(r['case'] for r in ref))==95 and Counter(r['group'] for r in ref)=={'kept':47,'added':48},'95 条配对不闭合')
    require(len(set(r['plant_id'] for r in ref))==14,'植株数不闭合')
    table(OUT/'reference.csv',ref)
    table(OUT/'projection.csv',projections)
    save(OUT/'geometry.json',geo_rows)
    save(OUT/'inputs_ok.json',{k:sha(OUT/k) for k in ['geometry.json','reference.csv','projection.csv','manifest.json']})
def verify_files(p):
    for f,h in read(p).items():require(sha(OUT/f)==h,'文件摘要不符 '+f)

def line_fit(data,cfg):
    axis,cloud,u,bits=data
    grid=cl.station_grid(cl.native_spacing(*data,cfg)/axis.length)
    band=cl.endpoint_band(axis,cloud,bits,cfg['support'])
    sections=cl.section_profile(*data,grid,cfg,True,band)
    good=np.array([s['status']=='supported' for s in sections],dtype=bool)
    span=cl.spans(grid,good,[axis.length],cfg,band)
    out=dict(status='rejected',support_fraction=span['support_fraction'],reason='insufficient_continuous_support')
    if span['full']:
        try:
            value=cl.interval_measure('PCC',grid,sections,span['indices'],[0.,1.],axis.points[[0,-1]],grid[0],cfg)
            out.update(status='full',S_mm=value['S_mm'],reason='')
        except ValueError as err:out['reason']=str(err)
    return out

def predict_one(case):
    key=case['case']
    cloud=np.load(CLEAN/(case['plant_id']+'.npy'),mmap_mode='r',allow_pickle=False)
    path=np.array(case['path_mm'])
    tips=path[[0,-1]]
    data,r0=geo.laser_input(path,cloud,CFG,SPEC['r0_quantile'])
    length=data[0].length
    config,kappa=geo.scaled(CFG,SPEC,r0,length,preserve_seedlings=True)
    chord=math.dist(*tips)
    base=dict(case=key,plant_id=case['plant_id'],lower_node_id=case['a'],node_id=case['b'],D_mm=chord)
    basic={'WUR_Edge_Chord':math.dist(path[-2],path[-1]),CHORD:chord,PATH:length}
    estimates={m:dict(S_mm=v,status='full',reason='',support_fraction=1.) for m,v in basic.items()}
    # A new attempt folder avoids reusing half-written Octave outputs after interruption.
    folder=OUT/'treeqsm'/key/str(time.time_ns())
    fits=geo.measure(data,r0,config,folder,key)
    estimates.update({m:fits[k] for k,m in previous.SINGLE.items()})
    straight,sr=geo.laser_input(tips,cloud,CFG,SPEC['r0_quantile'])
    adapted,sk=geo.scaled(CFG,SPEC,sr,straight[0].length,preserve_seedlings=True)
    estimates[LINE[0]]=line_fit(straight,adapted)
    estimates[LINE[1]]=line_fit(straight,config)
    results=[]
    for method in METHODS+LINE:
        rec=estimates[method]
        val=float(rec['S_mm']) if rec['status']=='full' else None
        if val is not None:require(math.isfinite(val) and val>0,'无效长度 '+key+method)
        scaled,scale=(adapted,sk) if method==LINE[0] else (config,kappa)
        results.append(dict(**base,method=method,status=rec['status'],reason=rec.get('reason',rec['status'] if val is None else ''),
                     length_mm=val,Q_mm=val-chord if val is not None else None,
                     support_fraction=rec.get('support_fraction',rec.get('official_surface_coverage')),
                     r0_mm=sr if method in LINE else r0,kappa=scale,gap_threshold_mm=scaled['support']['max_gap_mm'],
                     initial_axis_mm=chord if method in LINE else length))
    sel=folder/'selection.json'
    return dict(case=key,rows=results,fits=fits,tree_selection=str(sel.relative_to(OUT)),tree_sha256=sha(sel))

def checkpoint(p):
    z=read(p)
    require(z['sha256']==hashlib.sha256(encode(z['data'])).hexdigest(),'断点损坏 '+p.name)
    data=z['data']
    require(data['case']==p.stem and sha(OUT/data['tree_selection'])==data['tree_sha256'],'断点不匹配 '+p.name)
    require([r['method'] for r in data['rows']]==METHODS+LINE,'方法不全 '+p.name)
    return data['rows']

def run_cases(cases):
    all_rows=[];failed=[];done=0
    for idx,case in enumerate(cases,1):
        key=case['case']
        p=OUT/'receipts'/(key+'.json')
        t=time.monotonic()
        cached=p.exists()
        if not cached:
            log(f'开始 {idx}/{len(cases)}  {key}')
            try:
                result=predict_one(case)
                save(p,dict(sha256=hashlib.sha256(encode(result)).hexdigest(),data=result))
            except Exception as ex:
                failed.append(key)
                log(f'计算异常，保留现场并继续下一条  {key}  {ex}\n'+traceback.format_exc())
                continue
        data=checkpoint(p)
        done+=1
        all_rows.extend(data)
        if not cached or idx%10==0 or idx==len(cases):
            label='断点已校验' if cached else '已保存'
            log(f'{label} {done}/{len(cases)}  {key}  {time.monotonic()-t:.1f} 秒')
    require(not failed,'存在计算异常，未进入正式评分。重跑同一命令可重试 '+', '.join(failed))
    require(len(all_rows)==len(cases)*9 and len({(r['case'],r['method']) for r in all_rows})==len(all_rows),'预测数异常')
    for name,methods in [('predictions.csv',METHODS),('controls.csv',LINE)]:
        table(OUT/name,[r for r in all_rows if r['method'] in methods])
    files=['inputs_ok.json','predictions.csv','controls.csv']+['receipts/'+c['case']+'.json' for c in cases]
    save(OUT/'sealed.json',{k:sha(OUT/k) for k in files})

def score(cases):
    verify_files(OUT/'sealed.json')
    verify_files(OUT/'inputs_ok.json')
    keys={c['case'] for c in cases}
    ref={r['case']:r for r in rows(OUT/'reference.csv') if r['case'] in keys}
    long=rows(OUT/'predictions.csv')+rows(OUT/'controls.csv')
    methods=METHODS+LINE
    require(len(long)==len(keys)*9 and {(r['case'],r['method']) for r in long}==set(itertools.product(keys,methods)),'封存文件缺行')
    errors={m:{} for m in methods}
    index={}
    for r in long:
        k,m=r['case'],r['method']
        index[k,m]=r
        truth=float(ref[k]['manual_length_mm'])
        r.update(group=ref[k]['group'],manual_length_mm=truth,signed_error_mm=None,absolute_error_mm=None)
        if r['status']=='full':
            err=float(r['length_mm'])-truth
            errors[m][k]=err
            r.update(signed_error_mm=err,absolute_error_mm=abs(err))
        else:require(not r['length_mm'],'拒测记录不应有测量值')
    table(OUT/'scored.csv',[r for r in long if r['method'] in METHODS])
    table(OUT/'controls_scored.csv',[r for r in long if r['method'] in LINE])
    checks=[]
    for r in rows(PILOT/'wur_comparison.csv'):
        k=r['id']
        if k not in keys:continue
        m={'indexed':PCC,'line':LINE[0],'chord':CHORD}[r['mode']]
        val=index[k,m]['length_mm']
        same=(not val and not r['length']) or bool(val and r['length'] and abs(float(val)-float(r['length']))<1e-5)
        checks.append(dict(case=k,method=m,pilot=r['length'],current=val,consistent=int(same)))
    table(OUT/'pilot_replay.csv',checks)
    require(len(checks)==(72 if MODE=='full' else 6) and all(r['consistent'] for r in checks),'与已核验小试不一致，请查看 pilot_replay.csv')
    common=set.intersection(*(set(errors[m]) for m in METHODS))
    bend={k:float(index[k,PATH]['Q_mm']) for k in sorted(keys)}
    table(OUT/'curvature.csv',[dict(case=k,group=ref[k]['group'],path_minus_chord_mm=v,above_5mm=int(v>5)) for k,v in bend.items()])
    groups={'all':keys,'kept':{k for k in keys if ref[k]['group']=='kept'},'added':{k for k in keys if ref[k]['group']=='added'},
            'common_seven':common,'above_5mm':{k for k,v in bend.items() if v>5},'at_most_5mm':{k for k,v in bend.items() if v<=5},
            'common_pcc_controls_chord':set.intersection(*(set(errors[m]) for m in [PCC,CHORD,*LINE]))}
    stats=[];plants=[]
    for m in methods:
        e=errors[m]
        for group,ids in groups.items():
            if group=='common_seven' and m not in METHODS:continue
            if group=='common_pcc_controls_chord' and m not in [PCC,CHORD,*LINE]:continue
            valid=sorted(ids & e.keys())
            byplant={ref[k]['plant_id'] for k in valid}
            perplant=[np.mean([abs(e[k]) for k in valid if ref[k]['plant_id']==pid]) for pid in sorted(byplant)]
            stats.append(dict(method=m,scope=group,denominator=len(ids),coverage=len(valid)/len(ids) if ids else None,
                    plants=len(byplant),plant_equal_mae_mm=float(np.mean(perplant)) if perplant else None,
                    **metrics([e[k] for k in valid])))
        for pid in sorted({v['plant_id'] for v in ref.values()}):
            ids={k for k in keys if ref[k]['plant_id']==pid}
            plants.append(dict(plant_id=pid,method=m,denominator=len(ids),**metrics([e[k] for k in sorted(ids & e.keys())])))
    table(OUT/'summary.csv',stats)
    table(OUT/'per_plant.csv',plants)
    paired=[]
    for m,n in itertools.combinations(methods,2):
        for group,ids in [('pairwise',keys),('common_seven',common)]:
            if group=='common_seven' and (m in LINE or n in LINE):continue
            overlap=sorted(ids & errors[m].keys() & errors[n].keys())
            a=np.array([errors[m][k] for k in overlap])
            b=np.array([errors[n][k] for k in overlap])
            delta=np.abs(a)-np.abs(b)
            paired.append(dict(method=m,comparator=n,scope=group,common_n=len(a),plants=len({ref[k]['plant_id'] for k in overlap}),
                mae_a_mm=np.abs(a).mean() if len(a) else None,mae_b_mm=np.abs(b).mean() if len(a) else None,
                mean_delta_abs_error_mm=delta.mean() if len(a) else None,median_delta_abs_error_mm=np.median(delta) if len(a) else None,
                wins=int(sum(delta<-1e-8)),ties=int(sum(abs(delta)<=1e-8)),losses=int(sum(delta>1e-8))))
    table(OUT/'paired.csv',paired)
    table(OUT/'status_counts.csv',[dict(method=m,status=s,reason=r,count=n) for (m,s,r),n in Counter((r['method'],r['status'],r['reason']) for r in long).items()])
    result=dict(mode=MODE,cases=len(keys),plants=len({r['plant_id'] for r in ref.values()}),main_predictions=len(keys)*7,
                controls=len(keys)*2,common_seven=len(common),median_excess_mm=float(np.median(list(bend.values()))),
                above_1mm=sum(v>1 for v in bend.values()),above_2mm=sum(v>2 for v in bend.values()),above_5mm=len(groups['above_5mm']),
                pilot_comparisons=len(checks),zero_silhouette_views=sum(int(r['views_both_near_silhouette'])==0 for r in ref.values()))
    save(OUT/'counts.json',result)
    txt=['# TomatoWUR 静态节间复算' if MODE=='full' else '# 两条记录测试，不用于论文','',
         f"共 {len(keys)} 条，{result['plants']} 株，七法共同输出 {len(common)} 条。骨架弧弦差超过 5 mm 的有 {result['above_5mm']} 条。",'',
         '各方法按自己的完整输出计算误差。比较优劣请另看 paired.csv 的共同样本。最后两行是补充对照。','',
         '|方法|完整输出|MAE (mm)|RMSE (mm)|有符号偏差 (mm)|','|---|---:|---:|---:|---:|']
    for r in stats:
        if r['scope']!='all':continue
        v=['—' if r[k] is None else f'{r[k]:.4f}' for k in ('mae_mm','rmse_mm','signed_bias_mm')]
        txt.append(f"|{r['method']}|{r['n']}/{r['denominator']}|"+'|'.join(v)+'|')
    txt+=['','这是已曝光数据的读取修正。各方法使用给定静态端点。人工尺量的弧弦约定和叶柄、花序区别仍待核实。投影支持不代表独立 RGB 真值。']
    atomic(OUT/'结果摘要.md',('\n'.join(txt)+'\n').encode())
    verify_files(OUT/'sealed.json')
    return result

def check_done():
    receipt=read(OUT/'DONE.json')
    require(receipt['mode']==MODE,'运行类型不符')
    verify_files(OUT/'inputs_ok.json')
    verify_files(OUT/'sealed.json')
    for f,h in receipt['files'].items():require(sha(OUT/f)==h,'结果摘要不符 '+f)
    for name in read(OUT/'sealed.json'):
        if name.startswith('receipts/'):checkpoint(OUT/name)
    n=95 if MODE=='full' else 2
    require(len(rows(OUT/'scored.csv'))==7*n and len(rows(OUT/'controls_scored.csv'))==2*n,'结果数量不符')
    log(f"校验通过，{n} 条节间，七法 {7*n} 条记录，补充对照 {2*n} 条记录。")
    log(('正式复算完成' if MODE=='full' else '两条测试完成')+'。结果目录 '+str(OUT))

def main(args):
    info=manifest()
    p=OUT/'manifest.json'
    if p.exists():
        require(info==read(p),'代码、输入文件或环境有变化，禁止混合旧断点。请保留现场。')
    elif args.check: raise RuntimeError('还没有运行记录')
    else:save(p,info)
    if (OUT/'DONE.json').exists():return check_done()
    if args.check:raise RuntimeError('尚未完成。已保存 '+str(len(list((OUT/'receipts').glob('*.json'))))+' 条断点。')
    log('开始 '+('正式复算' if MODE=='full' else '小样本测试')+'，原始资料与旧实验保持只读。')
    if not (OUT/'inputs_ok.json').exists():build()
    verify_files(OUT/'inputs_ok.json')
    cases=read(OUT/'geometry.json')
    if MODE=='smoke':cases=[c for c in cases if c['case'] in SMALL]
    require(len(cases)==(95 if MODE=='full' else 2),'输入数量错误')
    if not (OUT/'sealed.json').exists():run_cases(cases)
    log('预测已封存，开始评分及小试复核。')
    result=score(cases)
    outputs=['sealed.json','scored.csv','controls_scored.csv','summary.csv','paired.csv','per_plant.csv','counts.json','curvature.csv','pilot_replay.csv','status_counts.csv','结果摘要.md']
    save(OUT/'DONE.json',dict(**result,finished=stamp(),files={f:sha(OUT/f) for f in outputs}))
    check_done()

if __name__=='__main__':
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument('--smoke',action='store_true',help='只测两条，独立保存')
    cli.add_argument('--check',action='store_true',help='只检查已完成结果')
    args=cli.parse_args()
    MODE='smoke' if args.smoke else 'full'
    OUT=HERE/('测试结果' if args.smoke else '正式结果')
    OUT.mkdir(exist_ok=True)
    with (OUT/'run.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:sys.exit('已有相同任务在运行，请勿重复启动。')
        try:main(args)
        except KeyboardInterrupt:
            log('已中断。保留已完成节间，重新运行同一命令即可继续。')
            sys.exit(130)
        except Exception:
            log(traceback.format_exc()+'本次未通过校验，请保留 run.log 和断点。')
            sys.exit(1)
