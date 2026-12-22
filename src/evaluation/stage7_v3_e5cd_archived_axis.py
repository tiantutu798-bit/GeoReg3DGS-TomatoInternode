"""Post-seal replay of the shared v1/v2 axis only for structural comparison."""
import numpy as np

from stage7_e5cd_predict import modal_axis
from stage7_v3_e5cd_execution import ADAPTER, LOG, PROTOCOL, SOURCE, read, table
from stage7_v3_e5cd_geometry import ground, ground_z


def main():
    plan=read(PROTOCOL)
    cfg=read(ADAPTER)
    geometry=cfg["geometry"]
    old=cfg["frozen_centerline_adapter"]
    records=[]
    for plant,day in plan["scans"]:
        key=f"{plant}_{day}"
        xyz=np.load(SOURCE/"condition_a_input"/f"{key}.npy",mmap_mode="r",allow_pickle=False)
        a,_=modal_axis(xyz,old)
        meta=read(SOURCE/"condition_b_input"/f"{key}_features.json")
        b=np.asarray(meta["stem_axis_mm"])
        ids=np.load(SOURCE/"condition_b_input"/f"{key}_ids.npy",mmap_mode="r",allow_pickle=False)
        coef,origin,_,_=ground(xyz,geometry)
        positive=(xyz[:,2]-ground_z(xyz,coef,origin))>geometry["floor_clearance"]
        baselines=[float(coef[2]),float(xyz[ids==1,2].min())]
        tops=[float(np.quantile(xyz[positive,2],geometry["upper_extent_quantile"])),
              float(np.quantile(xyz[ids>0,2],geometry["upper_extent_quantile"]))]
        for condition,axis,base,top in zip(("A","B"),(a,b),baselines,tops):
            low,high=(axis[:,2].min(),axis[:,2].max()) if len(axis) else (None,None)
            records.append(dict(condition=condition,plant_id=plant,date=day,
                axis_z_min=low,axis_z_max=high,axis_height_coverage=(high-low)/max(1,top-base) if len(axis) else 0.,
                source="read_only_replay_same_v1_v2"))
        print(key,flush=True)
    table(LOG/"archived_axis_replay.csv",records,sealed=True)


if __name__=="__main__":
    main()
