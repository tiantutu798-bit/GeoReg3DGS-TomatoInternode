"""Authenticate a historical batch with its preregistered manifest before making a v4 copy."""
from pathlib import Path
from shutil import copytree

from stage5_pcc_v4_prediction import load
from stage5_pcc_bfs_preflight import ROOT,digest

V2="20261206_stage5_pcc_formal_v2"
V3="20261206_stage5_pcc_formal_v3"
V4="20261207_stage5_pcc_formal_v4"
CONFIG=ROOT/"configs/stage5_pcc_preregistration_20261207_v4.json"
ARCHIVE=ROOT/"logs"/V3/"final_sha256.json"
ARCHIVE_V2=ROOT/"logs"/V2/"final_sha256.json"


def checked_files(directory, version=V2):
    directory=Path(directory).resolve()
    cfg=load(CONFIG)
    if version==V2:
        manifest, expected=ARCHIVE_V2,cfg["v2_batch_manifest_sha256"]
    elif version==V3:
        manifest, expected=ARCHIVE,cfg["parent_batch_manifest_sha256"]
    else:
        raise ValueError(f"Unexpected v4 parent batch {version}")
    if digest(manifest)!=expected:
        raise ValueError("Signed parent batch manifest changed")
    signed=load(manifest)["files"]
    prefix=directory.relative_to(ROOT).as_posix()+"/"
    known={key:value for key,value in signed.items() if key.startswith(prefix)}
    current={p.relative_to(ROOT).as_posix() for p in directory.rglob("*") if p.is_file()}
    if not known or current!=known.keys():
        raise ValueError(f"Missing or unlisted historical result under {directory}")
    for name,sha in known.items():
        if digest(ROOT/name)!=sha:
            raise ValueError(f"Historical result changed: {name}")
    return known


def verified_copy(source,destination,records):
    source=Path(source).resolve()
    prefix=source.relative_to(ROOT).as_posix()+"/"
    if not records or any(not key.startswith(prefix) for key in records):
        raise ValueError("Mismatched source registry")
    copytree(source,destination)
    for name,expected in records.items():
        target=destination/name.removeprefix(prefix)
        if digest(target)!=expected:
            raise ValueError(f"Copied payload changed: {target}")
