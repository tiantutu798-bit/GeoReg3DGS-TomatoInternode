"""Score immutable predictions, then run separate endpoint-conditioned comparisons."""
from common import *
import stage5_pcc_v4_treeqsm_adapter as tq
from learning import direct
TIERS=('metric_chord','same_source_arc')
def rows_for(plant):
    memory=eligible(plant);arc=arc_refs(plant);up=upstream(plant)
    out=[]
    for r in memory:
        x=uid(r)
        for tier,flag in zip(TIERS,['metrology_chord_eligible','same_source_arc_path_both_dates']):
            if r[flag]!='1':continue
            d,t=r['date_from'],r['date_to']
            a,b=r['source_edge_nodes'],r['target_edge_nodes']
            target=float(r['delta_chord_mm']) if tier==TIERS[0] else arc[t,b]-arc[d,a]
            out.append(dict(plant=plant,id=x,d=d,t=t,a=a,b=b,tier=tier,truth=target,upstream=up[x,tier]))
    require(tuple(sum(x['tier']==k for x in out) for k in TIERS)==sizes(plant),plant+' 固定分母不符')
    return out
def refs(plant,records):
    gs=scans(plant)
    roster=inv(plant)
    needed={x[k] for x in records if not x['upstream'] for k in ('d','t')}
    g={d:scanpaths(gs[d]) for d in needed if d in gs}
    labels={d:reference(plant,d,s,roster.get(d)) for d,s in g.items()}
    return g,labels
def assign(label,s,nodes):
    if not label:return {}
    ref=label['reference_nodes']
    support=None
    if nodes and label['info']['status']=='multiview_fallback_pass':support=sc.multiview_pair_support(ref,nodes,s)
    return sc.daily_assignment(ref,nodes,2.5,support)
def evaluate_auto(p,plant,records,gs,labels):
    checked(p/'sealed')
    data=read(p/'sealed/predictions.json')
    out=[];stats=[];mapping={}
    for arm in sorted({k.split('|')[0] for k in data}):
        for x in records:
            row=dict(x,arm=arm,status=x['upstream'],reason='historical_upstream' if x['upstream'] else '')
            out.append(row)
            if row['status']:continue
            d,t=x['d'],x['t']
            name='|'.join([arm,d,t])
            if not labels.get(d) or not labels.get(t):
                row.update(status='L1',reason='registration_unavailable');continue
            if name not in data:
                row.update(status='L3',reason='missing_window');continue
            pair=data[name];ends=[]
            for k,day in zip(['a','b'],[d,t]):
                side=pair[k];key=name+'|'+k
                if key not in mapping:mapping[key]=assign(labels[day],gs[day],side['nodes'])
                mapped=mapping[key]
                ids=x[k].split('-')
                if len(ids)!=2 or not set(ids)<=set(mapped):
                    row.update(status='L3',reason='missing_node_'+k);break
                nodes=tuple(mapped[i][0] for i in ids)
                edge=direct(side).get(nodes)
                if not edge:
                    row.update(status='L3',reason='not_direct_'+k);break
                ends.append((edge,nodes))
            if row['status']:continue
            (a,aa),(b,bb)=ends
            chosen=pair['matched_edges'].get(a)
            if b!=chosen or any(pair['matched_nodes'].get(i)!=j for i,j in zip(aa,bb)):
                row.update(status='L4',reason='false_link' if chosen else pair['reasons'].get(a,'abstain'));continue
            z=pair['pred'][a]
            field='S' if x['tier']==TIERS[1] else 'D'
            if field not in z:
                row.update(status='L5',reason=z.get('reason'),state=z.get('state'));continue
            err=z[field]-x['truth']
            row.update(status='success' if abs(err)<=2.5 else 'L6',pred=z[field],error=err)
        for tier in TIERS:
            rr=[v for v in out if v['arm']==arm and v['tier']==tier]
            stats.append(dict(plant=plant,arm=arm,tier=tier,**summary(rr),
                         windows=len({(z['d'],z['t']) for z in rr if z['status']=='success'}),
                         wrong=sum(z['reason']=='false_link' for z in rr)))
    save(p/'assignments.json',mapping)
    table(p/'auto_rows.csv',out);table(p/'auto_summary.csv',stats)
    checked(p/'sealed')
    return stats
def diagnose(p,records):
    # Original P1 semantic diagnostic, exactly as sealed. No optimization on these labels.
    z=read(A/'07_bfs_recoverability/semantic_candidates.json')
    require(sha(A/'07_bfs_recoverability/semantic_candidates.json')==read(A/'07_bfs_recoverability/semantic_seal.json')['sha256'],'P1 语义预测封存')
    a=read(A/'07_bfs_recoverability/assignments.json')
    rr=rows(A/'07_bfs_recoverability/BFS_Q0_Q5.csv')
    hit={(r['id'],r['tier']) for r in rr if r['q']=='3' and r['status']=='L4_ITA'}
    edges={(r['date_from'],r['date_to'],r['source_edge']):r for r in z['predictions']['3']['edges']}
    result=[]
    for x in records:
        if (x['id'],x['tier']) not in hit:continue
        ids=[]
        for day,k in [(x['d'],'a'),(x['t'],'b')]:
            m=a['Q3_'+day]
            ids.append(direct(z['Q3'][day])[tuple(m[v][0] for v in x[k].split('-'))])
        raw=edges.get((x['d'],x['t'],ids[0]),{})
        result.append(dict(x,source=ids[0],truth_edge=ids[1],proposed=raw.get('proposed_target'),
            chosen=raw.get('target_edge'),score=raw.get('score'),margin=raw.get('margin'),reason=raw.get('reason','no_row')))
    require(len(result)==23,'Q3 拒配行数不一致')
    table(p/'P1_Q3_ITA_audit.csv',result)
def judge(p):
    records=rows_for('BFS')
    diagnose(p,records)
    stats=evaluate_auto(p,'BFS',records,*refs('BFS',records))
    # The gate is based only on BFS. It is an engineering decision, not a test of significance.
    lookup={(r['arm'],r['tier']):r for r in stats}
    def ranking(a):
        chord,path=[lookup[a,k] for k in TIERS]
        return (path['success'],chord['success'],-path['wrong']-chord['wrong'],chord['windows'])
    original=ranking('original_ita')
    candidates=[]
    for a in sorted(set(k for k,_ in lookup)-{'original_ita'}):
        s,c,neg,w=ranking(a)
        if (s>=1 or (c>=2 and w>=2)) and neg>=original[2] and (s,c)>original[:2]:candidates.append(a)
    winner=max(candidates,key=ranking) if candidates else None
    save(p/'decision.json',dict(arm=winner,advance_auto=bool(winner),endpoint_diagnostic=True,
         training_sha256=sha(p/'training.npz'),metrics=stats))
    put(p/'report.md',f"""# P3 自动前端开发验证
七个相邻窗口按两日期同时留出。BFS 为开发株，重复日期不独立。ITA 使用原求解器的双日窗口，未沿用多日状态。
原始节点及两种学习前端均用同一评分器。order 为带插入和删除代价的单调关联对照。
进入跨株自动验证的方法为 {winner or '无，第四阶段仅做给定端点诊断'}。
wrong 只统计固定参考内可归属的错误边，不代表全图精确率。各臂完整结果见 auto_summary.csv。
""")
def endpoints(p,plant,records,gs,labels):
    req=defaultdict(dict);out=[];jobs=[]
    for x in records:
        if x['tier']!='same_source_arc':continue
        row=dict(x,status=x['upstream'],reason='historical_upstream' if x['upstream'] else '')
        out.append(row)
        if row['status']:continue
        k=(0,x['id'])
        for d,key in [(x['d'],'a'),(x['t'],'b')]:
            if not labels.get(d):
                row.update(status='L1',reason='reference_registration_unavailable');break
            ids=x[key].split('-')
            ref=labels[d]['reference_nodes']
            if len(ids)!=2 or not set(ids)<=set(ref):
                row.update(status='blocked',reason='reference_endpoint_unavailable');break
            req[d][k]=np.array([ref[j] for j in ids])
        if not row['status']:jobs.append((k,row))
    data,why=pccinputs(plant,gs,req)
    for i,(k,x) in enumerate(jobs):
        dd=x['d'],x['t']
        if any((k,d) not in data for d in dd):
            x.update(status='crop_rejected',reason=[why.get((k,d)) for d in dd],PCC='rejected',TreeQSM='rejected');continue
        inputs=[data[k,d] for d in dd]
        m=cl.evaluate_pair(inputs,cfg)[1]['PCC']
        models=[]
        for d,(axis,pts,u,bits) in zip(dd,inputs):
            day=tq.run_day(p/'octave'/f'case_{i}_{d}',x['id']+'|'+d,pts,axis.points[[0,-1]],
                           float(axis.radius_prior(.5)),u,axis.length,cfg['treeqsm'])
            require(not day.get('exit_code') and day['status']!='treeqsm_runtime_failure',
                    f'TreeQSM 运行异常 {plant} case {i} {d}，保留工程回执')
            models.append(day)
        t=tq.pair_result(models)
        x.update(status='evaluated')
        for method,z in [('PCC',m),('TreeQSM',t)]:
            x[method]=z['status'];x[method+'_reason']=z['reason']
            if z['status']=='full':x[method+'_error']=z['delta']['S_mm']-x['truth']
    for x in out:
        for m in ['PCC','TreeQSM']:x.setdefault(m,'not_run')
    require(len(out)==sizes(plant)[1],plant)
    table(p/'endpoint_rows.csv',out)
    return out
def report_transfer(p,rr,auto):
    stats=[]
    for name in ['CH','BBH','pooled']:
        g=[r for r in rr if name in (r['plant'],'pooled')]
        same=[r for r in g if r['PCC']==r['TreeQSM']=='full']
        for m in ['PCC','TreeQSM']:
            errors=[abs(r[m+'_error']) for r in g if r[m]=='full']
            stats.append(dict(group=name,method=m,N=len(g),full=len(errors),success=sum(e<=2.5 for e in errors),
                no_run=sum(r[m]=='not_run' for r in g),MAE=np.mean(errors) if errors else None,common=len(same),
                paired_MAE=np.mean([abs(r[m+'_error']) for r in same]) if same else None))
    table(p/'endpoint_summary.csv',stats)
    save(p/'summary.json',dict(endpoint=stats,automatic=auto or 'blocked_by_BFS_gate'))
    put(p/'report.md',f"""# P4 历史留出株的冻结扩展
CH 10 对，BBH 3 对。两株此前有历史评分。本轮未用其评分做参数选择。PCC 和 TreeQSM 使用相同的给定端点和裁剪点。
共同完整输出 {stats[-1]['common']}/13。未运行、局部、拒测均不产生全长误差。共同样本为零时不可估计相对优势。
自动分支 {'已独立封存和评分' if auto else '未达到 BFS 放行条件，未执行'}。给定端点结果不得并入自动分母。
""")

