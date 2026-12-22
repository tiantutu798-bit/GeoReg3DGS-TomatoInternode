"""Daily station classifier, direct-edge association and prediction-only PCC."""
from common import *
from scipy.signal import find_peaks
from scipy.ndimage import gaussian_filter1d
def features(s):
    if len(s['stem'])<2 or not s.get('scale_ok') or not s.get('pose_ok'):return None
    axis=cl.Axis(s['stem'])
    pts=reg.read_cloud(track(s['surface']))
    grid=np.arange(.5,axis.length,.5)/axis.length
    if len(grid)<4:return None
    centers=axis.curve(grid)
    tree=cKDTree(pts)
    feats=[];angles=[]
    for center,tan in zip(centers,axis.curve.derivative()(grid)):
        tan=tan/max(np.linalg.norm(tan),1e-9)
        nearby=pts[tree.query_ball_point(center,10.)]-center
        z=nearby@tan
        rvec=nearby-z[:,None]*tan
        radii=np.linalg.norm(rvec,axis=1)
        theta=np.arctan2(rvec[:,1],rvec[:,0])
        f=[]
        for lo,hi in [(0,2.5),(2.5,5),(5,9)]:
            for start,end in [(-4,-1.25),(-1.25,1.25),(1.25,4)]:
                m=(lo<=radii)&(radii<hi)&(start<=z)&(z<end)
                bins=np.histogram(theta[m],bins=12,range=(-np.pi,np.pi))[0]
                f.extend([np.log1p(m.sum()),np.count_nonzero(bins),bins.max()/max(1,m.sum()),
                          abs(np.exp(1j*theta[m]).sum())/max(1,m.sum())])
        m=(radii>=2.5)&(radii<8)&(abs(z)<2.5)
        w=np.exp(1j*theta[m]).sum()
        angles.append(float(np.rad2deg(np.angle(w))%360) if abs(w)>1 else None)
        feats.append(f)
    x=np.array(feats)
    return dict(X=np.c_[x,x-gaussian_filter1d(x,6,axis=0),np.gradient(x,axis=0)],
                centers=centers,angles=angles)
def daily(p,plant):
    graphs=scans(plant)
    days=DAYS if plant=='BFS' else sorted(graphs)
    feat={};gs={}
    p.mkdir(parents=True)
    for d in days:
        s=scanpaths(graphs[d]);gs[d]=s
        f=features(s);feat[d]=f
        if f is not None:np.savez_compressed(p/(d+'.npz'),X=f['X'])
    return gs,feat
def trainset(p,gs,feat):
    x=[];y=[];dates=[]
    # Only single-day BFS targets. Both dates in each validation window are excluded from its forest.
    inventory=inv('BFS')
    for d in DAYS:
        lab=reference('BFS',d,gs[d],inventory[d])
        require(lab is not None and feat[d] is not None,d+' 缺少 BFS 训练资产')
        tree=cKDTree(np.array(list(lab['reference_nodes'].values())))
        f=feat[d]
        dist=tree.query(f['centers'])[0]
        keep=(dist<=1.5)|(dist>=3.)
        x.append(f['X'][keep]);y.extend((dist[keep]<=1.5).astype(int));dates.extend([d]*int(keep.sum()))
    np.savez_compressed(p,X=np.vstack(x),y=np.asarray(y),dates=np.array(dates),plant=np.array(['BFS']))
def forest(p,source,exclude,test,folder):
    track(source)
    save(p/'job.json',dict(training=source,exclude=exclude,test={d:folder/(d+'.npz') for d in test if (folder/(d+'.npz')).exists()}))
    run([RF,'-I','-B',K/'forest.py',p],p)
    z=read(p/'probabilities.json')
    require(not set(z['train_dates']).intersection(exclude),'泄漏')
    return z['pred']
def make(s,f,prob,mode):
    pts=[]
    if f is not None:
        require(len(prob)==len(f['centers']),'missing prediction')
        pr=gaussian_filter1d(np.asarray(prob,dtype=float),1.)
        for i in find_peaks(pr,height=.35,distance=7,prominence=.07)[0]:
            pts.append((f['centers'][i],float(pr[i]),f['angles'][i]))
        if mode=='fusion':
            for n in sorted(s['nodes'],key=lambda n:-n['confidence']):
                if n['axis_order'] or n['branch_id']!='main':continue
                pt=np.array(n['xyz'])
                j=np.argmin(np.linalg.norm(f['centers']-pt,axis=1))
                if pr[j]>=.12 and all(np.linalg.norm(pt-q[0])>=3.5 for q in pts):
                    pts.append((pt,float(n['confidence']),n['azimuth']))
    nodes=[];edges=[]
    for j,(x,conf,angle) in enumerate(sorted(pts,key=lambda x:x[0][2])):
        n=dict(id='J'+str(j),xyz=x.tolist(),height=float(x[2]),azimuth=angle,views=0,
               confidence=conf,axis_order=0,branch_id='main',parent_node=nodes[-1]['id'] if nodes else '')
        if nodes:
            a=nodes[-1]
            edges.append(dict(id='D'+str(j),lower=a['id'],upper=n['id'],type='adjacent',confidence=min(conf,a['confidence']),
                  azimuth=None,chord_mm=float(np.linalg.norm(x-a['xyz'])),bridged_axis_sections=0))
        nodes.append(n)
    return seq.frames.with_bypass_candidates(dict(s,nodes=nodes,edges=edges))
def direct(s):return {(e['lower'],e['upper']):e['id'] for e in s['edges'] if e['type']=='adjacent'}
def order(a,b):
    # Monotone alignment with one-to-one order, explicit insertion/deletion and abstention.
    x,y=a['nodes'],b['nodes'];n,m=len(x),len(y)
    dp=np.full((n+1,m+1),np.inf);dp[0,0]=0
    back={}
    for i,j in itertools.product(range(n+1),range(m+1)):
        if not i+j:continue
        opts=[]
        if i:opts.append((dp[i-1,j]+.42,i-1,j))
        if j:opts.append((dp[i,j-1]+.42,i,j-1))
        if i*j:
            v,w=x[i-1],y[j-1]
            hz=abs(v['height']-w['height'])
            rel=abs(v['height']/max(1,a['top'])-w['height']/max(1,b['top']))
            angle=.5 if None in (v['azimuth'],w['azimuth']) else abs((v['azimuth']-w['azimuth']+180)%360-180)/180
            cost=.40*hz/14+.35*rel/.22+.25*angle
            if hz<=25 and cost<.84:opts.append((dp[i-1,j-1]+cost,i-1,j-1))
        dp[i,j],u,v=min(opts)
        back[i,j]=u,v
    i,j=n,m;nodes={}
    while i+j:
        u,v=back[i,j]
        if i-u==j-v==1:nodes[x[i-1]['id']]=y[j-1]['id']
        i,j=u,v
    t=direct(b)
    edges={e:t[nodes[l],nodes[h]] for (l,h),e in direct(a).items() if (nodes.get(l),nodes.get(h)) in t}
    return nodes,edges,{}
def match(left,right,a,b,method):
    if not a['nodes'] or not b['nodes']:return {},{},{}
    if method=='order':return order(a,b)
    z=seq.sequence(dict(dates=[left,right],scans={left:a,right:b}),'ITA-Full')
    return (seq.ids(z['nodes'],'node'),seq.ids(z['edges'],'edge'),
            {r['source_edge']:r['reason'] for r in z['edges']})
def seal_predictions(p,plant,gs,windows):
    blobs={};requests=defaultdict(dict);pending=[]
    for d,t,a,b,arm,method in windows:
        nodes,edges,reasons=match(d,t,a,b,method)
        endpoint=[{n['id']:n['xyz'] for n in s['nodes']} for s in (a,b)]
        dest={v:k for k,v in direct(b).items()}
        predictions={}
        for (l,u),eid in direct(a).items():
            if edges.get(eid) not in dest:continue
            v,w=dest[edges[eid]]
            if (nodes.get(l),nodes.get(u))!=(v,w):continue
            before,after=[np.array([g[i],g[j]]) for g,(i,j) in zip(endpoint,[(l,u),(v,w)])]
            z=dict(target=edges[eid],D=float(np.linalg.norm(after[0]-after[1])-np.linalg.norm(before[0]-before[1])))
            predictions[eid]=z
            k=(0,f'{arm}_{d}_{t}_{eid}')
            requests[d][k]=before;requests[t][k]=after
            pending.append((k,d,t,z))
        key='|'.join([arm,d,t])
        require(key not in blobs,'duplicate window')
        blobs[key]=dict(a={k:a[k] for k in ('nodes','edges')},b={k:b[k] for k in ('nodes','edges')},
                       matched_nodes=nodes,matched_edges=edges,reasons=reasons,pred=predictions)
    data,why=pccinputs(plant,gs,requests)
    for k,d,t,z in pending:
        if (k,d) not in data or (k,t) not in data:
            z.update(state='rejected',reason=[why.get((k,v)) for v in [d,t]])
        else:
            x=cl.evaluate_pair([data[k,d],data[k,t]],cfg)[1]['PCC']
            z.update(state=x['status'],reason=x.get('reason'),interval=x.get('u_interval'))
            if z['state']=='full':z['S']=x['delta']['S_mm']
    save(p/'predictions.json',blobs)
    seal(p)
def dev(p):
    gs,f=daily(p/'features','BFS')
    trainset(p/'training.npz',gs,f)
    windows=[]
    for a,b in zip(DAYS,DAYS[1:]):
        print('P3 日期留出',a,b,flush=True)
        pred=forest(p/'models'/(a+'_'+b),p/'training.npz',[a,b],[a,b],p/'features')
        for mode in ['learned','fusion','original']:
            pair=[gs[d] if mode=='original' else make(gs[d],f[d],pred.get(d,[]),mode) for d in [a,b]]
            for method in (['ita','order'] if mode!='original' else ['ita']):
                windows.append((a,b,*pair,mode+'_'+method,method))
    seal_predictions(p/'sealed','BFS',gs,windows)
def transfer(p,plant,source,arm):
    gs,f=daily(p/'features',plant)
    pred=forest(p/'model',source,[],sorted(gs),p/'features')
    mode,method=arm.split('_')
    graphs={d:make(gs[d],f[d],pred.get(d,[]),mode) for d in gs}
    # Construct adjacent windows from the full available scan calendar, without eligibility labels.
    dates=sorted(gs)
    windows=[(a,b,graphs[a],graphs[b],arm,method) for a,b in zip(dates,dates[1:])]
    seal_predictions(p/'sealed',plant,gs,windows)

