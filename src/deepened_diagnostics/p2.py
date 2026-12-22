"""BFS shared sections and equal-budget Gaussian loss factorial."""
from common import *
import common
def prepare_sources():
    src=track(S/'stage6_v3_gaussians.py').read_text()
    old='loss = rgb_loss + .7*alpha_loss + .035*depth_loss + .018*scale_loss'
    require(src.count(old)==1,'训练代码变动')
    # Term 0 is omitted entirely so that a disabled term cannot propagate NaNs.
    src=src.replace(old,"loss = rgb_loss\n            if flags[0]=='1': loss=loss+.7*alpha_loss\n            if flags[1]=='1': loss=loss+.035*depth_loss\n            if flags[2]=='1': loss=loss+.018*scale_loss")
    src=src.replace('    args = p.parse_args()',"""    p.add_argument('--bits',required=True)
    args = p.parse_args()
    flags=args.bits
    torch.manual_seed(792)
    np.random.seed(792)""")
    fuse=track(S/'13_bfs_surface_v7.py').read_text()
    old='("summary.json", "holdout_metrics.csv", "modeling_monitor.csv")'
    require(fuse.count(old)==1,'融合脚本变动')
    fuse=fuse.replace(old,'("summary.json", "modeling_monitor.csv")')
    compile(src,'train.py','exec');compile(fuse,'fuse.py','exec')
    return src,fuse
def fit(path,d,bits,metric):
    src,fuse=prepare_sources()
    receipt=path/'fit_verified.json'
    if receipt.is_file():
        lock=read(receipt)
        checkhash(Path('/'),lock['inputs'])
        checkhash(path,lock['outputs'])
        for f in lock['inputs']:track(f)
        print('复用已校验训练臂',d,bits,flush=True)
        return path/'fusion/gaussian_surface_mm.ply',path/'fit/modeling_renders'
    if path.exists():
        path.rename(path.with_name(path.name+'_failed_'+stamp()))
    put(path/'train.py',src);put(path/'fuse.py',fuse)
    require(shutil.disk_usage(path).free>15*1024**3,'可用磁盘不足 15 GiB')
    track(metric/'initialization.npz')
    for f in sorted((metric/'training_views').glob('*.npz')):track(f)
    run([GS,'-I','-B','-u',path/'train.py',metric,path/'fit','--steps','600','--variant','b2',
         '--bits',bits,'--crop-to-foreground','--monitor-every','200'],path/'training')
    info=read(path/'fit/summary.json')
    require(info['steps']==600 and not info['rolled_back_steps'],str(info))
    try:
        run([PY,'-I','-B',path/'fuse.py',metric,path/'fit','--output-dir',path/'fusion',
             '--voxel-mm','.45','--min-alpha','.50'],path/'fusion_log')
    except RuntimeError:
        # Preserve the failure receipt. Only an explicit no-support result is a scientific non-detection.
        reason='No Gaussian samples had repeated multi-view depth support'
        if reason not in (path/'fusion_log/run.log').read_text(errors='replace'):raise
        save(path/'fusion/empty_surface.json',dict(reason=reason))
    inputs=[metric/'initialization.npz',*sorted((metric/'training_views').glob('*.npz'))]
    save(receipt,dict(inputs={str(track(x)):common.seen[track(x)] for x in inputs},
         outputs={str(x.relative_to(path)):sha(x) for x in path.rglob('*') if x.is_file()}))
    return path/'fusion/gaussian_surface_mm.ply',path/'fit/modeling_renders'
def template(d,s,rec):
    lab=reference('BFS',d,s,rec)
    require(lab is not None,'BFS 参考配准不可用 '+d)
    info=lab['info']
    graph=read(R/rec['graph']);m=graph['meta']['transform']
    def align(x):
        return reg.transform(np.asarray(x)*1000,np.asarray(info['rotation']),np.asarray(info['translation_mm']))
    raw=np.loadtxt(track(R/rec['annotations']),usecols=(0,1,2,6),ndmin=2)
    p=align((raw[:,:3]+m['translate'])@np.array(m['rotate']).T/m['scale_div'])
    stem=p[raw[:,3]==7];pet=p[raw[:,3]==9]
    require(min(len(stem),len(pet))>0,'STEM/STALK 不可用 '+d)
    tips=lab['reference_nodes']; axes={}
    for e in graph['edges']:
        a,b=str(e['source']),str(e['target'])
        if e['type']!='STEM' or a not in tips or b not in tips:continue
        x=e.get('path') or e.get('anchors')
        require(x and len(x)>1,'缺公开参考轴')
        ax=cl.Axis(align(x))
        # External station coordinates and radius prior shared by every arm.
        if ax.length<3:continue
        take,u=ax.crop(stem,5.)
        if len(take)<5:continue
        radius=np.linalg.norm(stem[take]-ax.curve(u),axis=1)
        r=float(np.clip(np.median(radius),.6,4.5))
        ax.radius_prior=lambda x,r=r:np.full_like(np.asarray(x,dtype=float),r)
        grid=cl.station_grid(.75/ax.length)
        band=min(1.1,.85*r)/ax.length
        grid=grid[(grid>=band)&(grid<=1-band)]
        if len(grid):axes[a+'-'+b]=(ax,grid,r)
    require(axes,d+' 无可评分截面')
    return axes,stem,pet,tips,info
def measure(d,arm,surface,renders,meta,tmp):
    axes,stem,pet,tips,info=tmp
    if arm not in ('B1','B2') and surface.with_name('empty_surface.json').exists():
        track(surface.with_name('empty_surface.json'))
        gridrows=[dict(date=d,arm=arm,edge=k,station=i,u=float(u),ok=0,reason='empty_surface',n=0)
                   for k,(ax,grid,r) in axes.items() for i,u in enumerate(grid)]
        j=[dict(date=d,arm=arm,node=k,stalk_recall_1mm=0.,support=False) for k,x in tips.items()
           if np.any((np.linalg.norm(pet-x,axis=1)>=2)&(np.linalg.norm(pet-x,axis=1)<=8))]
        return gridrows,j,dict(date=d,arm=arm,N=len(gridrows),passed=0,rate=0.,stem_to_surface_median=None,
                  stem_to_surface_p95=None,stalk_recall=0.,joints=len(j),reason='empty_surface')
    v=PlyData.read(track(surface))['vertex'].data
    pts=np.column_stack([v[k] for k in 'xyz']).astype(float)
    crops={}
    for name,(ax,grid,r) in axes.items():
        idx,u=ax.crop(pts,float(cl.roi_radius(r,cfg['support'])))
        crops[name]=(ax,pts[idx],idx,u)
    if arm=='B1':
        require({'view_indices','view_weights'}<=set(v.dtype.names),'B1 缺视图来源')
        inp={k:str(resolve(meta[k])) for k in ('poses','calibration','mvs')}
        require(any(Path(inp['mvs']).glob('depth*.dmap')),'B1 缺深度头')
        bits={}
        for key,x,inf in mvs.b1_support(inp,v,d,crops,{}):
            require(inf['mapped_modeling_views']>0,str(inf))
            if inf['unmapped_crop_view_ids']:print('B1 uncredited view IDs',d,key,inf['unmapped_crop_view_ids'],flush=True)
            bits[key]=x
    else:
        cloud=dict(surface=str(surface),metric=str(resolve(meta['metric'])),renders=str(renders))
        # The frozen support worker uses an old output-directory guard. Here the
        # allowed render roots are the declared historical cache or this arm only.
        require(renders==resolve(meta['gaussian_renders']) or renders.is_relative_to(common.new.parent/'verified_arms'),renders)
        with np.load(track(Path(cloud['metric'])/'initialization.npz')) as f:origin=f['center_mm']
        alpha=read(surface.with_name('surface_summary.json'))['min_alpha']
        xyz=np.vstack([x[1] for x in crops.values()])-origin
        bits={k:np.zeros(len(x[1]),dtype=np.uint16) for k,x in crops.items()}
        files=sorted(renders.glob('*.npz'));require(files,'缺渲染缓存')
        for f in files:
            train=track(Path(cloud['metric'])/'training_views'/f.name)
            with np.load(train) as data:pose=data['view']
            cam=-pose[:3,:3].T@pose[:3,3]+origin
            flags=project(xyz,np.zeros(3),train,track(f),alpha)[0]
            j=0
            for name,(ax,x,idx,u) in crops.items():
                bits[name][flags[j:j+len(x)]]|=mvs.azimuth_bit(cam-ax.points[[0,-1]].mean(axis=0))
                j+=len(x)
    rr=[]
    for name,(ax,x,idx,u) in crops.items():
        grid=axes[name][1]
        profiles=cl.section_profile(ax,x,u,bits[name],grid,cfg,True,(0.,1.))
        for i,y in enumerate(profiles):
            rr.append(dict(date=d,arm=arm,edge=name,station=i,u=float(grid[i]),ok=int(y['status']=='supported'),
                reason=y['status'],sectors=y.get('point_sectors'),empty_deg=y.get('point_empty_deg'),
                shift=y.get('center_shift_mm'),bootstrap=y.get('center_bootstrap_mm'),n=y['n']))
    tree=cKDTree(pts)
    err=tree.query(stem)[0]
    joints=[]
    for nid,x in tips.items():
        dist=np.linalg.norm(pet-x,axis=1)
        near=pet[(dist>=2)&(dist<=8)]
        if not len(near):continue
        error=tree.query(near)[0]
        joints.append(dict(date=d,arm=arm,node=nid,n=len(error),stalk_recall_1mm=np.mean(error<=1),
            stalk_p90_mm=np.quantile(error,.9),support=np.mean(error<=1)>=.5))
    require(joints,d+' 无叶柄参考')
    stats=dict(date=d,arm=arm,N=len(rr),passed=sum(r['ok'] for r in rr),rate=np.mean([r['ok'] for r in rr]),
               stem_to_surface_median=np.median(err),stem_to_surface_p95=np.quantile(err,.95),
               stalk_recall=np.mean([r['stalk_recall_1mm'] for r in joints]),joints=len(joints))
    return rr,joints,stats
def execute(p):
    gs=scans('BFS');inventory=inv('BFS')
    cache_dir=p.parent/'verified_arms'
    cache_dir.mkdir(exist_ok=True)
    save(p/'arm_location.json',dict(path=cache_dir))
    scores=[];pairs=[];effects=[]
    for d in DAYS:
        s=scanpaths(gs[d]);tmp=template(d,s,inventory[d])
        meta=cache['BFS_'+d];folder=p/d
        save(folder/'reference_transform.json',tmp[-1])
        members=['B1','B2']+([''.join(t) for t in itertools.product('01',repeat=3)] if d in ABL else [])
        data={}
        for arm in members:
            work=folder/arm
            print('P2',d,arm,flush=True)
            if arm in ('B1','B2'):
                surface=resolve(meta[arm]);renders=resolve(meta['gaussian_renders'])
            else:
                arm_path=cache_dir/d/arm
                surface,renders=fit(arm_path,d,arm,resolve(meta['metric']))
                track(arm_path/'fit_verified.json')
            grid,joint,x=measure(d,arm,surface,renders,meta,tmp)
            table(work/'sections.csv',grid);table(work/'stalk.csv',joint);save(work/'metrics.json',x)
            scores.append(x);data[arm]=grid
            require([(r['edge'],r['station'],r['u']) for r in grid]==[(r['edge'],r['station'],r['u']) for r in data['B1']],d+' unmatched grid')
            if arm=='B2':
                for a,b in zip(data['B1'],grid):
                    pairs.append(dict(date=d,edge=a['edge'],station=a['station'],u=a['u'],B1=a['ok'],B2=b['ok'],
                        B1_reason=a['reason'],B2_reason=b['reason'],difference=b['ok']-a['ok']))
        if d in ABL:
            arms=[r for r in scores if r['date']==d and len(r['arm'])==3]
            require(len(arms)==8,'损失组合缺失')
            for f in ['A','Z','S','AZ','AS','ZS','AZS']:
                for metric in ['rate','stem_to_surface_median','stem_to_surface_p95','stalk_recall']:
                    effects.append(dict(date=d,term=f,metric=metric,contrast=None if any(r[metric] is None for r in arms) else sum(
                        r[metric]*math.prod(2*int(r['arm']['AZS'.index(k)])-1 for k in f) for r in arms)/4))
    table(p/'paired_sections.csv',pairs);table(p/'by_day.csv',scores);table(p/'effects.csv',effects)
    report={k:np.mean([r[k] for r in pairs]) for k in ('B1','B2','difference')}
    report.update(N=len(pairs),loss_arms=24,days=len(DAYS),b2_only=sum(x['difference']==1 for x in pairs),
                  b1_only=sum(x['difference']==-1 for x in pairs),
                  macro_delta=np.mean([x['rate'] for x in scores if x['arm']=='B2'])-np.mean([x['rate'] for x in scores if x['arm']=='B1']))
    import response
    response.evaluate(p/'detector',cache_dir)
    save(p/'summary.json',report)
    put(p/'report.md',f"""# P2 共享截面与损失消融
BFS 八期共有 {len(pairs)} 个固定内部站位。B1 通过率 {report['B1']:.2%}，B2 通过率 {report['B2']:.2%}。
仅 B2 通过 {report['b2_only']} 个，仅 B1 通过 {report['b1_only']} 个。逐日等权差 {100*report['macro_delta']:.2f} 个百分点。
该分母由公开主茎轴按 0.75 mm 标称间距和共同端部排除带产生。不可与旧表 286、322 直接拼接。
三期各 8 臂为固定 600 步短预算。A、Z、S 对应显式 alpha、深度、尺度损失。RGB 保持原前景权重和裁剪。
detector/detector_response.csv 给出固定 B2 主轴下按日期留出的节点检测召回率和精确率。
公开同源点云仅作非训练参照，不能证明独立物理精度。stalk_recall 衡量节点附近叶柄表面 1 mm 支持，不能直接解释成叶腋检出率。
""")

