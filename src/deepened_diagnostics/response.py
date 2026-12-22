"""Station detector response to controlled geometry changes on BFS only."""
from common import *
import learning
def evaluate(p,arm_root):
    p.mkdir()
    gs,f=learning.daily(p/'inputs','BFS')
    learning.trainset(p/'train.npz',gs,f)
    records=[];inventory=inv('BFS')
    for d in DAYS:
        s=gs[d];label=reference('BFS',d,s,inventory[d])
        ref=label['reference_nodes']
        tests={'B1':resolve(cache['BFS_'+d]['B1']),'B2':resolve(cache['BFS_'+d]['B2'])}
        if d in ABL:
            for bits in itertools.product('01',repeat=3):
                key=''.join(bits)
                tests[key]=arm_root/d/key/'fusion/gaussian_surface_mm.ply'
        folder=p/d;folder.mkdir()
        feats={}
        for k,path in tests.items():
            if path.with_name('empty_surface.json').exists():
                feats[k]=None;continue
            a=learning.features(dict(s,surface=str(path)))
            feats[k]=a
            if a is not None:np.savez_compressed(folder/(k+'.npz'),X=a['X'])
        pred=learning.forest(folder/'forest',p/'train.npz',[d],tests,folder)
        for k,feat in feats.items():
            graph=learning.make(s,feat,pred.get(k,[]),'learned')
            matches=sc.daily_assignment(ref,graph['nodes'],2.5)
            n=len(graph['nodes'])
            records.append(dict(date=d,arm=k,reference=len(ref),predicted=n,matched=len(matches),
                recall=len(matches)/len(ref) if ref else None,
                precision=len(matches)/n if n else None,matched_ids=sorted(matches)))
    table(p/'detector_response.csv',records)
    put(p/'README.md','各日排除当日训练标签。所有表面共用冻结 B2 主轴和同一开发株分类器。对已配准的公开主茎节点做 2.5 mm 一对一匹配。结果只解释固定主轴时的检测响应，不能替代各自独立提轴的全自动性能。')

