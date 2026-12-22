"""Read-only LOPO startup audits. This entry point never loads scoring labels."""
import argparse
import csv
from collections import Counter, defaultdict
from datetime import datetime
from fnmatch import fnmatchcase
from hashlib import file_digest
import json
import os
from pathlib import Path
import re
from stat import S_IMODE
import subprocess
from time import monotonic
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
BATCH = '20261207_stage6_lopo_startup'
LOG = ROOT / 'logs' / BATCH
BFS = 'configs/phase2_bfs_v7_7_frozen.json'
ITA = 'configs/stage3_bfs_ita_v7_3_frozen.json'
TJR = 'configs/stage4_bfs_tjr_v2_6_frozen.json'
TJR_BATCH = 'configs/stage4_tjr_bfs_v2_6_final_frozen.json'
PCC = 'configs/stage5_pcc_mechanism_e6_frozen_v4_20261207.json'
PCC_SEAL = 'configs/stage5_bfs_pcc_v4_frozen.json'
FOLDS = 'configs/stage5_pcc_3fold_lopo_manifest_v4_20261207.json'
ACCEPTANCE = 'results/33A/20261207_stage5_pcc_formal_v4/formal_e6_acceptance.json'
SPLITS = 'configs/split_folds_3fold_lopo.csv'
VIEW_LEDGER = 'reference/07/20261202_v2_3fold/views_with_folds.csv'
ROSTER = 'reference/07/20261203_v3_4_3fold/'
HASHES = {
    PCC_SEAL: '987138f982038566bd95f7d6bd4e3e52f9795e2bf47688c951931b5910921be5',
    PCC: '66a39b503017617e49588f367b6abddb60df1a5d9770bc0d280b0600f46dfb33',
    FOLDS: '2ce9f1f194eca7d76f8d86ba2f34fd9b14746dbfec4542888f986f05460c6a57',
    ACCEPTANCE: '769c6e3b8ff958bdbea0a3485ee1537fb46a5ce093a9524a8d48a8a2c2d0b3cf',
    BFS: '8ce44b33ba9358a9ca13c46b398fcff6faccd629877b30b717fe12ad8e2181aa',
    ITA: '7f57d25bea98014fa53f2fa528b46a6ee8b4ffa0c42da68339557292e20b0c5d',
    TJR: '6ecd98c153374b900ce810949217894cf6b1287bda5e32652caadc4b6a7661e9',
    TJR_BATCH: 'f47d714f5a40fe7912d348470f99753be7fe7c8d8793eb3a111fb8d11aaf0fc6',
    SPLITS: '6e20b46b1afd23b548b2ddff4cf55dd4577e56fc03f7b99723abebb49e3a5871',
    ROSTER + 'all_temporal_edge_candidates_v3_4.csv':
        '49826826f39cd20e09b92f8d269cc87822f43c4b7a19c5ec6020b9c56aa48a79',
    ROSTER + 'eligible_pairs_detailed_v3_4.csv':
        '3fd7fb4914372e5aa2b077687007238cf3640920cf40b61323b38698149c1220',
}

# Aggregate counts from the stage-one release and stage-five LOPO manifest.
DENOMINATORS = {
    'BFS': (46, 0, 31, 0, 25, 22, 9),
    'BBH': (16, 6, 4, 0, 0, 0, 3),
    'CH': (59, 0, 43, 0, 27, 25, 10),
}
EXPECTED_ABSENCES = {
    ('BBH', '2025-06-26'): 'rgb_missing_task_record',
    ('CH', '2025-07-01'): 'rgb_missing_task_record',
    ('CH', '2025-07-08'): 'same_day_reference_scale_missing_task_record',
    ('CH', '2025-07-11'): 'rgb_missing_task_record',
    ('CH', '2025-07-12'): 'rgb_missing_task_record',
}


def stamp():
    return datetime.now(ZoneInfo('Asia/Shanghai')).isoformat()


def read_json(path):
    return json.loads((ROOT / path).read_text(encoding='utf-8'))


def digest(path):
    with (ROOT / path).open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def save(path, data):
    with path.open('x', encoding='utf-8') as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
        stream.write('\n')


def write_csv(path, rows):
    with path.open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def verify_hashes(expected):
    records = {}
    for path, sha in expected.items():
        try:
            actual = digest(path)
        except FileNotFoundError:
            actual = None
        records[path] = {'expected_sha256': sha, 'actual_sha256': actual, 'matches': actual == sha}
    return records


def command(argv):
    """Capture brief version probes without writing to the frozen tree."""
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', GIT_OPTIONAL_LOCKS='0')
    proc = subprocess.run(argv, cwd=LOG, env=env, text=True, capture_output=True, timeout=45)
    return {'argv': list(map(str, argv)), 'exit_code': proc.returncode,
            'output': (proc.stdout + proc.stderr).splitlines()[:12]}


def validate_startup():
    checks = verify_hashes(HASHES)
    if not all(row['matches'] for row in checks.values()):
        save(LOG / 'upstream_verification.json', {'authority': checks, 'status': 'hash_mismatch'})
        raise SystemExit('Authority hash mismatch. See upstream_verification.json.')
    pcc, seal, res, folds = map(read_json, (PCC, PCC_SEAL, ACCEPTANCE, FOLDS))
    with (ROOT / SPLITS).open(encoding='utf-8-sig', newline='') as stream:
        split = list(csv.DictReader(stream))
    field_names = ('fold_id', 'dev_plant', 'val_plant', 'test_plant')
    fold_order = lambda rows: [tuple(row[name] for name in field_names) for row in rows]
    contract_conditions = {
        'mechanism_sealed': seal['status'] == 'stage5_mechanism_sealed',
        'lopo_inactive': seal['scope']['LOPO'] == 'folds not activated',
        'formal_e6_passed': res['formal_E6_executed'] and res['passed'],
        'linked_to_v4': res['lopo_sha256'] == HASHES[FOLDS] and res['mechanism_sha256'] == HASHES[PCC],
        'same_fold_order': fold_order(split) == fold_order(folds['folds']),
        'three_folds_blocked': len(folds['folds']) == 3 and all(
            row['activation'] == 'blocked_pending_fold_specific_upstream_splits_and_thresholds'
            for row in folds['folds']
        ),
        'v77_geometry': read_json(BFS)['primary_geometry'] == 'B2'
            and read_json(BFS)['comparator_geometry'] == 'B1',
        'single_track': read_json(TJR_BATCH)['pcc']['dual_track_geometry_allowed'] is False,
    }
    past_hashes = {group: verify_hashes(pcc[group]) for group in
                   ('env_sha256', 'code_sha256', 'upstream_sha256')}
    # The v7.7 code and prediction-only artifacts are part of the BFS replay authority.
    bfs = read_json(BFS)
    v77_code = verify_hashes(bfs['prediction_code'])
    # Cross-check the frozen ITA predictor and independent v3.4 scoring entry as code only.
    v73_code = verify_hashes(read_json(ITA)['prediction_code'])
    scorer_path = 'scripts/20c_ita_scoring_v3_4.py'
    dump = {
        'checked_at': stamp(), 'authority': checks, 'conditions': contract_conditions,
        'stage5_frozen_hashes': past_hashes, 'v77_prediction_code': v77_code,
        'v73_prediction_code': v73_code,
        'scorer_code_sha256': {scorer_path: digest(scorer_path)},
        'reference_access': 'Only the two mandated roster SHA-256 digests. No CSV rows parsed here.',
    }
    save(LOG / 'upstream_verification.json', dump)
    groups = [*past_hashes.values(), v77_code, v73_code]
    n_mismatches = sum(not item['matches'] for group in groups for item in group.values())
    print(f'Authority {len(checks)}/{len(checks)}, linked conditions {sum(contract_conditions.values())}/{len(contract_conditions)}; '
          f'extended hash checks {sum(map(len, groups))}, mismatches {n_mismatches}')
    return pcc, n_mismatches == 0 and all(contract_conditions.values())


def validate_environment(pcc):
    colmap = ROOT / 'env/colmap/bin/colmap'
    openmvs = ROOT / 'env/bin/DensifyPointCloud'
    tjr_root = Path(os.environ.get("MPSPLAT_ROOT", str(ROOT / "external/mpsplat")))
    octave = next(Path(p) for p in pcc['env_sha256'] if p.endswith('/bin/octave-cli'))
    mpsplat = tjr_root / 'mpsplat'
    treeqsm = octave.parents[2] / 'TreeQSM-2.4.1'
    prediction_python = next(Path(p) for p in pcc['env_sha256'] if p.endswith('/plant3dgs/bin/python3.13'))
    probes = {name: command(argv) for name, argv in {
        'COLMAP': [colmap, '--version'],
        'OpenMVS': [openmvs, '--help'],
        'Octave': [octave, '--version'],
        'TreeQSM revision': ['git', '-C', treeqsm, 'rev-parse', 'HEAD'],
        'TreeQSM source status': ['git', '-C', treeqsm, 'status', '--porcelain', '--', 'src'],
        'mpsplat revision': ['git', '-C', mpsplat, 'rev-parse', 'HEAD'],
        'mpsplat source status': ['git', '-C', mpsplat, 'status', '--porcelain'],
        'TJR': [tjr_root / 'venv/bin/python', '-B', '-c',
                'import sys, torch, gsplat; print(sys.version.split()[0]); print(torch.__version__); '
                'print(torch.backends.mps.is_available()); print(gsplat.__file__)'],
        'Prediction Python': [prediction_python, '--version'],
        'Hardware': ['/usr/sbin/sysctl', 'hw.model', 'hw.memsize', 'vm.swapusage'],
    }.items()}
    expected = {
        'COLMAP': 'COLMAP 4.2.1',
        'OpenMVS': 'v2.4.0',
        'Octave': pcc['octave_version'],
        'TreeQSM revision': pcc['treeqsm_commit'],
        'mpsplat revision': pcc['gsplat_mps_commit'],
        'Prediction Python': 'Python ' + pcc['prediction_python'],
    }
    ok = all(needle in '\n'.join(probes[name]['output']) for name, needle in expected.items())
    # DensifyPointCloud exits 1 after successfully displaying help and the version.
    ok &= probes['OpenMVS']['exit_code'] in (0, 1) and 'Available options:' in '\n'.join(probes['OpenMVS']['output'])
    ok &= all(probe['exit_code'] == 0 for name, probe in probes.items() if name != 'OpenMVS')
    ok &= not (probes['TreeQSM source status']['output'] or probes['mpsplat source status']['output'])
    tjr_output = probes['TJR']['output']
    ok &= len(tjr_output) == 4 and tjr_output[2] == 'True' and str(mpsplat / 'gsplat') in tjr_output[3]
    binaries = [colmap, ROOT / 'env/colmap-osx-arm64.lock.txt',
                *(ROOT / 'env/bin' / x for x in ('InterfaceCOLMAP', 'DensifyPointCloud', 'ReconstructMesh'))]
    save(LOG / 'environment_verification.json', dict(
        checked_at=stamp(), passed=bool(ok), probes=probes,
        local_binary_baseline_sha256={str(p.relative_to(ROOT)): digest(p) for p in binaries},
        baseline_note='COLMAP and OpenMVS hashes recorded locally; the E6 contract locks versions via startup '
                      'instruction and does not supply expected binary hashes for these tools.',
    ))
    print('Environment', 'pass' if ok else 'blocked')
    return bool(ok)


def prediction_input_index():
    """Inventory RGB roles by date using only the prediction ledger and filesystem metadata."""
    plants = ('BFS', 'BBH', 'CH')
    scans, missing_files = defaultdict(Counter), []
    with (ROOT / VIEW_LEDGER).open(encoding='utf-8-sig', newline='') as stream:
        for row in csv.DictReader(stream):
            plant, date, split = (row[key] for key in ('plant', 'date', 'split'))
            if plant not in plants:
                raise ValueError(f'Unexpected plant in prediction ledger: {plant}')
            scans[plant, date][split] += 1
            if split in ('modeling', 'holdout'):
                path = (ROOT.parent / row['rgb_path']).resolve()
                if not path.is_relative_to(ROOT.parent / 'TomatoPGT数据集') or path.suffix.lower() not in ('.jpg', '.jpeg'):
                    raise ValueError(f'Unexpected RGB path for {plant} {date}')
                if not path.is_file():
                    missing_files.append((plant, date, row['view_id'], split))
    records = []
    for plant, date in sorted(scans.keys() | EXPECTED_ABSENCES.keys()):
        counts = scans.get((plant, date), {})
        record = {
            'plant': plant, 'date': date, 'has_rgb_ledger': int(bool(counts)), 'total_views': sum(counts.values()),
            'modeling': counts.get('modeling', 0), 'holdout': counts.get('holdout', 0),
            'excluded_holdout_buffer': counts.get('excluded_holdout_buffer', 0),
            'unassigned_pose_unverified': counts.get('unassigned_pose_unverified', 0),
            'missing_rgb_files': sum(item[:2] == (plant, date) for item in missing_files),
            'task_date_status': EXPECTED_ABSENCES.get((plant, date), ''),
            'cache_state': 'pending_bfs_regression_gate' if counts else 'no_rgb_in_ledger',
        }
        if record['missing_rgb_files']:
            record['cache_state'] = 'rgb_input_file_missing'
        records.append(record)
    write_csv(LOG / 'prediction_input_inventory.csv', records)
    fields = ('candidate_axis0', 'candidate_axis1', 'identity_axis0', 'identity_axis1',
              'metric_chord', 'nonnegative_metric_chord', 'homologous_arc')
    folds = read_json(FOLDS)
    table = []
    for row in folds['folds']:
        plant = row['test_plant']
        counts = dict(zip(fields, DENOMINATORS[plant]))
        table.append(dict(fold=row['fold_id'], plant=plant, **counts,
                          metric_estimability='N/A' if counts['metric_chord'] == 0 else 'pending',
                          exposure='BFS development exposed' if plant == 'BFS' else 'see isolation audit',
                          score_status='not_run'))
    write_csv(LOG / 'aggregate_denominators.csv', table)
    require = Counter(plant for plant, _ in scans)
    if dict(require) != dict(BFS=13, BBH=13, CH=16):
        raise ValueError(f'Unexpected RGB scan counts: {require}')
    if sum(c['unassigned_pose_unverified'] for (plant, _), c in scans.items() if plant == 'BBH') != 21:
        raise ValueError('BBH unassigned view count differs from frozen instructions')
    print(f'RGB inventory: {dict(require)}, {len(missing_files)} missing modeling/holdout paths; no RGB decoded')


def frozen_bfs_inputs():
    """Verify the historical prediction archive and inventory calibration dependencies."""
    bfs = read_json(BFS)
    roots = {ROOT / 'results' / f'{n:02d}' for n in range(8, 15)}
    files = bfs['files']
    for entry in files:
        resolved = (ROOT / entry).resolve()
        if not any(resolved.is_relative_to(parent) for parent in roots):
            raise ValueError(f'Unexpected archive path: {entry}')
    checks = verify_hashes(files)
    rows = []
    for day, scan in bfs['scan_inputs'].items():
        path = scan['calibration']
        entry = read_json(path)
        nominal_source = entry['nominal_check_source']
        rows.append(dict(
            plant='BFS', date='2025-' + day, calibration_path=path,
            fit_source=entry['nominal_fit_source'], check_source=nominal_source,
            gate_status=entry['status'], groups=';'.join(entry['check_pairs']),
            uses_release_theoretical_length_for_prediction_gate='Validation_per_scan.csv' in nominal_source,
        ))
    write_csv(LOG / 'bfs_frozen_scale_provenance.csv', rows)
    save(LOG / 'bfs_frozen_input_verification.json', dict(
        checked_at=stamp(), checks=checks, new_predictions=0,
        status='archive_verification_only', accepted_cache_replay=False,
    ))
    failed = sum(not row['matches'] for row in checks.values())
    print(f'BFS archive: {len(files) - failed}/{len(files)} artifacts match; no reconstruction replay')
    return failed == 0


def allowed(path, patterns):
    parts = path.split('/')
    for pattern in patterns:
        target = pattern.split('/')
        if len(parts) < len(target):
            continue
        matches = all(fnmatchcase(value, rule) for value, rule in zip(parts, target))
        if matches and (len(parts) == len(target) or parts[0] in ('results', 'logs')):
            return True
    return False


def protection():
    before_path = LOG / 'protected_before_stage6.json'
    before = read_json(before_path)
    patterns = read_json(LOG / 'allowed_new_paths.json')['allowed_new_paths']
    snapshot = {}
    for folder in before['roots']:
        for name, directories, files in os.walk(ROOT / folder, followlinks=False):
            parent = Path(name)
            for item in files + [d for d in directories if (parent / d).is_symlink()]:
                path = parent / item
                relative = path.relative_to(ROOT).as_posix()
                state = path.lstat()
                snapshot[relative] = dict(mode=S_IMODE(state.st_mode), size=state.st_size, inode=state.st_ino,
                                          device=state.st_dev, mtime_ns=state.st_mtime_ns, ctime_ns=state.st_ctime_ns,
                                          **({'target': os.readlink(path)} if path.is_symlink() else {}))
    after_path = LOG / 'protected_after_stage6.json'
    save(after_path, dict(snapshot_at=stamp(), method=before['method'], roots=before['roots'], files=snapshot))
    old = before['files']
    added = sorted(snapshot.keys() - old.keys())
    diff = dict(
        before_sha256=digest(before_path), after_sha256=digest(after_path),
        missing=sorted(old.keys() - snapshot.keys()),
        modified=sorted(key for key in old.keys() & snapshot.keys() if old[key] != snapshot[key]),
        allowed_added=[key for key in added if allowed(key, patterns)],
        unauthorized_added=[key for key in added if not allowed(key, patterns)],
    )
    save(LOG / 'protected_diff_stage6.json', diff)
    print({key: len(diff[key]) for key in ('missing', 'modified', 'allowed_added', 'unauthorized_added')})
    return not any(diff[key] for key in ('missing', 'modified', 'unauthorized_added'))


def run_timed(name, argv):
    """Serialize preflight steps and record elapsed time, peak RSS, swap, input and exit."""
    before = command(['/usr/sbin/sysctl', '-n', 'vm.swapusage'])['output']
    started, begin = stamp(), monotonic()
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE='1', GIT_OPTIONAL_LOCKS='0')
    result = subprocess.run(['/usr/bin/time', '-l', *argv], cwd=ROOT, text=True, capture_output=True, env=env)
    metrics = re.search(r'(?m)^\s*(\d+)\s+maximum resident set size', result.stderr)
    footprint = re.search(r'(?m)^\s*(\d+)\s+peak memory footprint', result.stderr)
    row = dict(task=name, started_at=started, elapsed_s=round(monotonic() - begin, 3),
               peak_rss_bytes=int(metrics[1]) if metrics else None,
               peak_memory_footprint_bytes=int(footprint[1]) if footprint else None,
               swap_before=before, swap_after=command(['/usr/sbin/sysctl', '-n', 'vm.swapusage'])['output'],
               exit_code=result.returncode, human_hours=0, failure=result.returncode != 0,
               input_scope={
                   'check_contracts_and_environment': '11 authority contracts, 300 extended digest entries and 10 version probes',
                   'index_prediction_inputs': '2,813 view ledger rows and modeling/holdout path metadata',
                   'verify_bfs_predictor_inputs': 'v7.7 frozen prediction artifacts only',
                   'classify_parameters': 'v7.7, v7.3, v2.6, PCC v4 and linked implementation configs',
                   'compare_protected_files': 'protected tree metadata with allowlist',
               }.get(name),
               argv=argv, stdout=result.stdout, stderr=result.stderr)
    with (LOG / 'e9_events.jsonl').open('a', encoding='utf-8') as stream:
        stream.write(json.dumps(row, ensure_ascii=False) + '\n')
    print(result.stdout, end='')
    if result.returncode:
        print(result.stderr, end='')
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('verify', 'inputs', 'bfs-archive', 'protection', 'time'))
    parser.add_argument('command_args', nargs=argparse.REMAINDER)
    args = parser.parse_args()
    if args.action == 'time':
        name, *argv = args.command_args
        raise SystemExit(run_timed(name, argv))
    if args.action == 'verify':
        pcc, hashes_ok = validate_startup()
        versions_ok = validate_environment(pcc)
        raise SystemExit(0 if hashes_ok and versions_ok else 1)
    if args.action == 'inputs':
        prediction_input_index()
    if args.action == 'bfs-archive':
        raise SystemExit(0 if frozen_bfs_inputs() else 1)
    if args.action == 'protection':
        raise SystemExit(0 if protection() else 1)


if __name__ == '__main__':
    main()
