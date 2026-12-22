"""运行第四阶段预测沙盒，并记录 Python 对项目数据的实际打开。"""

import argparse
import collections
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

from stage4_tjr_preflight import BLIND, ROOT, digest
from stage4_tjr_protocol import BATCH, LOG, stage_path, write_json

RUN_DIRS = [stage_path(i) for i in range(22, 28)] + [LOG]
FORBIDDEN = [ROOT / "reference", *[ROOT / "results" / k for k in ("11", "15", "20", "20b", "21")],
             *[ROOT.parent / k for k in ("TomatoPGT数据集", "TomatoWUR数据集", "Pheno4D数据集")]]
BLIND_RULE = r"(^|[^a-zA-Z0-9])([Bb][Bb][Hh]|[Cc][Hh]|[Bb][Ii][Gg]_[Bb][Oo][Yy]_[Hh][Yy][Bb][Rr][Ii][Dd]|[Cc][Hh][Ee][Rr][Rr][Yy]|[Cc][Ee][Ll][Ee][Bb][Rr][Ii][Tt][Yy])([^a-zA-Z0-9]|$)"


def sub(path):
    return f"(subpath {json.dumps(str(path), ensure_ascii=False)})"


def profile(extra_blind_root=None):
    scope = " ".join(sub(p) for p in FORBIDDEN)
    write = " ".join(f"(require-not {sub(p)})" for p in RUN_DIRS)
    blind_root = " ".join(sub(p) for p in (ROOT.parent, extra_blind_root) if p is not None)
    return "\n".join(["(version 1)", "(allow default)", "(deny network*)",
                      f'(deny file-read* (require-all (require-any {blind_root}) (regex #"{BLIND_RULE}")))', f"(deny file-read* {scope})",
                      f"(deny file-write* (require-all {sub(ROOT.parent)} {write}))"])


def invoke(python, script, *args):
    for path in RUN_DIRS:
        path.mkdir(parents=True, exist_ok=True)
    command = ["/usr/bin/sandbox-exec", "-p", profile(), str(python), "-B", str(script), *map(str, args)]
    return subprocess.run(command, cwd=ROOT, check=True)


def audit(manifest, report):
    permitted = {Path(p).resolve() for p in manifest}
    exceptions = [str(path) for path in permitted if BLIND.search(str(path)) or any(path.is_relative_to(f) for f in FORBIDDEN)]
    if exceptions:
        raise ValueError("训练输入白名单中存在封锁路径")
    opens = collections.Counter()
    denied = collections.Counter()

    def hook(event, args):
        if event != "open" or isinstance(args[0], int) or not isinstance(args[0], (str, bytes, os.PathLike)):
            return
        path = Path(os.path.realpath(os.fsdecode(args[0])))
        if not path.is_relative_to(ROOT.parent):
            if BLIND.search(str(path)):
                denied[str(path)] += 1
                raise PermissionError(path)
            return
        writing = bool((args[2] or 0) & (os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC))
        batch_output = any(path.is_relative_to(d) for d in RUN_DIRS)
        script = path.parent == ROOT / "scripts" and path.suffix in (".py", ".pyc")
        if (BLIND.search(str(path.relative_to(ROOT.parent))) or any(path.is_relative_to(f) for f in FORBIDDEN)
            or (writing and not batch_output) or (not writing and not (path in permitted or batch_output or script))):
            denied[str(path)] += 1
            raise PermissionError(f"白名单未授权：{path}")
        opens[("write " if writing else "read ") + str(path.relative_to(ROOT.parent))] += 1

    def finish():
        write_json(report, dict(manifest_entries=len(permitted), opened=dict(opens), rejected_opens=dict(denied),
                                reference_reads=0, blind_reads=0, historical_writes=0, passed=not denied))

    sys.addaudithook(hook)
    return finish


def verify_sandbox(python, label="base"):
    with TemporaryDirectory(prefix="tjr-isolation-") as scratch:
        scratch = Path(scratch)
        blind = []
        for name in ("BBH", "CH", "BIG_BOY_HYBRID", "CHERRY"):
            path = scratch / f"probe_{name}_2025.txt"
            path.touch()
            blind.append(path)
        protected = [
            *blind, ROOT / "reference/07/20261203_v3_4_3fold/eligible_pairs.csv",
            ROOT / "results/21/20261204_ita_bfs_full11_v7_3/acceptance.csv",
        ]
        code = """import errno, sys
with open(sys.argv[1], 'rb') as stream:
    assert stream.read(1)
for name in sys.argv[2:]:
    try:
        open(name, 'rb').close()
    except OSError as exc:
        assert exc.errno == errno.EPERM, exc
        print(name, 'EPERM')
    else:
        raise RuntimeError(name)
import torch
x = torch.ones(1, device='mps')
assert x.item() == 1
print('MPS: pass')
"""
        command = ["/usr/bin/sandbox-exec", "-p", profile(scratch.resolve()), python, "-B", "-c", code, str(LOG / "preregistration.json"),
                   *map(str, protected)]
        result = subprocess.run(command, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError(result.stdout + result.stderr)
        write_json(stage_path(23) / f"sandbox_probe_{label}.json", dict(probes=result.stdout.splitlines(), passed=True))


def historical():
    # 沿用第三阶段口径，混合归档仅记录元数据，符号链接独立核验链接字符串。
    from concurrent.futures import ThreadPoolExecutor

    def inventory():
        for top in ("reference", "results", "logs", "scripts", "configs", "checkpoints", "reports"):
            for directory, dirs, names in os.walk(ROOT / top, followlinks=False):
                root = Path(directory)
                dirs[:] = sorted(d for d in dirs if not BLIND.search(d) and d not in (BATCH, "__pycache__"))
                for name in sorted(set(names) | {d for d in dirs if (root / d).is_symlink()}):
                    path = root / name
                    if (BLIND.search(name) or name == ".DS_Store" or name.startswith("stage4_tjr_")
                        or name.startswith("第四阶段")):
                        continue
                    if path.is_symlink() or path.is_file():
                        yield path

    def record(path):
        key = str(path.relative_to(ROOT))
        if path.is_symlink():
            target = os.readlink(path)
            return key, dict(link=target, sha256=hashlib.sha256(target.encode()).hexdigest())
        if BLIND.search(str(path.resolve().relative_to(ROOT))):
            raise ValueError(path)
        stat = path.stat()
        if path.suffix.lower() in (".zip", ".7z", ".tar", ".gz"):
            return key, dict(opaque_archive_metadata=[stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns])
        return key, dict(sha256=digest(path), mode=stat.st_mode & 0o777)

    with ThreadPoolExecutor(max_workers=6) as pool:
        return dict(pool.map(record, inventory()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("snapshot", "verify-history", "probe", "invoke"))
    p.add_argument("args", nargs=argparse.REMAINDER)
    args = p.parse_args()
    if args.action == "probe":
        verify_sandbox(*args.args)
    elif args.action == "invoke":
        invoke(*args.args)
    else:
        path = LOG / "historical_before.json"
        observed = historical()
        if args.action == "snapshot":
            write_json(path, observed)
        else:
            before = json.loads(path.read_text())
            changed = sorted(k for k, v in before.items() if observed.get(k) != v)
            added = sorted(observed.keys() - before.keys())
            write_json(LOG / "historical_verification.json", dict(checked=len(before), changed=changed,
                       added=added, passed=not changed and not added))
            if changed or added:
                raise ValueError("保护范围有变化")


if __name__ == "__main__":
    main()
