"""并行提取已完成的续训产物，记录共享候选图。"""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import time

from stage4_tjr_protocol import write_json
from stage4_tjr_v1_2a_protocol import load,stage
from stage4_tjr_v1_2a_run import RENDER,EXTRACT,SAM,execute

PLAN=stage(26)/"run_plan.json"


def describe(e):
    return e["source_group"],e["seed"],e["date"]


def job(e,phase):
    oracle=e["group"]=="T3-Oracle-Diag"
    args=[e["date"],e["path"],*(["--oracle"] if oracle else [])]
    label=f'{phase}_{e["source_group"]}_{e["seed"]}_{e["date"]}'
    if phase=="render":
        execute(RENDER,args,label,oracle=oracle)
    else:
        execute(EXTRACT,args,label,python=SAM,oracle=oracle)


def follow():
    while not PLAN.exists():
        time.sleep(10)
    entries=load(PLAN)["entries"]
    unique={e["path"]:e for e in entries if e["group"]!="FULL"}
    rendered=set()
    extracted=set()
    rendered_jobs={}
    extracted_jobs={}
    with ThreadPoolExecutor(max_workers=1) as gpu, ThreadPoolExecutor(max_workers=2) as cpu:
        while len(extracted)<len(unique):
            for func,active,processed in ((gpu,rendered_jobs,rendered),(cpu,extracted_jobs,extracted)):
                for key,future in list(active.items()):
                    if future.done():
                        future.result()
                        processed.add(key)
                        del active[key]
                        print(key, "渲染完成" if func is gpu else "融合及候选提取完成",flush=True)
            for path,item in unique.items():
                p=Path(path)
                if path not in rendered and path not in rendered_jobs and (p/"opened.json").exists() and (p/"checkpoint.pt").is_file():
                    if (p/"rendered.json").is_file():
                        rendered.add(path)
                    else:
                        rendered_jobs[path]=gpu.submit(job,item,"render")
                if path not in extracted and path not in extracted_jobs and path in rendered:
                    if (p/"extracted.json").is_file():
                        extracted.add(path)
                    else:
                        extracted_jobs[path]=cpu.submit(job,item,"extract")
            if len(extracted)<len(unique):
                time.sleep(8)
    write_json(stage(26)/"post_complete.json",dict(unique_runs=len(unique),entries=len(entries)))


if __name__=="__main__":
    follow()
