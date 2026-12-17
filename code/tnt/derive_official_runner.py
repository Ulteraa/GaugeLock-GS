# Consolidated from GaugeLock_TnT_Truck_NoBirth100K_v1/GaugeLock_TnT_Truck_NoBirth100K_v1/derive_official_runner.py
from __future__ import annotations
from protocol import scene_text
import hashlib
import json
import os
import subprocess
from pathlib import Path
from protocol import MONOMVS_COMMIT, MONOMVS_DERIVED, MONOMVS_OUTPUT, MONOMVS_SOURCE
COMMIT = MONOMVS_COMMIT
SOURCE = MONOMVS_SOURCE
DERIVED = MONOMVS_DERIVED
EXPECTED_BLOBS = {'datasets/tanks.py': 'e13363b14d3f07d54009f0cdcda0281d5b32a992', 'datasets/__init__.py': '36e74fa0cf5baf53af17888d3b47c9465c303786', 'test_dypcd_tnt_inter.py': '08c7f6d7747bbecde1ecd74673878f120ffe99fd', 'scripts/test_tnt_inter.sh': '429d1704f46d47be14a795e52f5bdd01d5e37114'}

def run(*args: str, cwd: Path | None=None) -> str:
    return subprocess.check_output(args, cwd=cwd, text=True).strip()

def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(8 << 20), b''):
            digest.update(block)
    return digest.hexdigest()

def replace_once(text: str, old: str, new: str, name: str, rows: list[dict]) -> str:
    count = text.count(old)
    if count != 1:
        raise RuntimeError(f'{name}: expected one occurrence, found {count}')
    rows.append({'name': name, 'occurrences': count})
    return text.replace(old, new, 1)

def verify_source() -> dict[str, str]:
    if not (SOURCE / '.git').exists():
        raise RuntimeError(f'missing Git checkout: {SOURCE}')
    actual_commit = run('git', '-C', str(SOURCE), 'rev-parse', 'HEAD')
    if actual_commit != COMMIT:
        raise RuntimeError(f'commit mismatch: {actual_commit} != {COMMIT}')
    tracked = run('git', '-C', str(SOURCE), 'status', '--short', '--untracked-files=no')
    if tracked:
        raise RuntimeError(f'official checkout has tracked changes: {tracked}')
    actual: dict[str, str] = {}
    for relative, expected in EXPECTED_BLOBS.items():
        blob = run('git', '-C', str(SOURCE), 'hash-object', relative)
        actual[relative] = blob
        if blob != expected:
            raise RuntimeError(f'blob mismatch for {relative}: {blob} != {expected}')
    return actual

def ensure_worktree() -> None:
    if DERIVED.exists():
        if not (DERIVED / '.git').exists():
            raise RuntimeError(f'non-worktree path exists: {DERIVED}')
        actual = run('git', '-C', str(DERIVED), 'rev-parse', 'HEAD')
        if actual != COMMIT:
            raise RuntimeError(f'derived worktree commit mismatch: {actual}')
        return
    subprocess.run(['git', '-C', str(SOURCE), 'worktree', 'add', '--detach', str(DERIVED), COMMIT], check=True)

def link_runtime_assets() -> None:
    for name in ('pre_trained_weights', 'checkpoints'):
        source = SOURCE / name
        target = DERIVED / name
        if not source.is_dir():
            raise RuntimeError(f'missing runtime asset directory: {source}')
        if target.is_symlink():
            if target.resolve() != source.resolve():
                raise RuntimeError(f'incorrect runtime symlink: {target}')
        elif target.exists():
            raise RuntimeError(f'unexpected derived runtime path: {target}')
        else:
            target.symlink_to(source, target_is_directory=True)

def main() -> None:
    blobs = verify_source()
    ensure_worktree()
    rows: list[dict] = []
    tanks_path = DERIVED / 'datasets/tanks.py'
    runner_path = DERIVED / 'test_dypcd_tnt_inter.py'
    patch_names = [scene_text('restrict_intermediate_scene_to_@SCENE_LOWER@'), scene_text('@SCENE_LOWER@_shape_safe_mvs_scaling'), scene_text('@SCENE_LOWER@_fusion_start_copied_from_train'), scene_text('@SCENE_LOWER@_confidence_copied_from_train'), scene_text('@SCENE_LOWER@_pixel_threshold_copied_from_train'), scene_text('@SCENE_LOWER@_relative_depth_threshold_copied_from_train'), scene_text('@SCENE_LOWER@_fusion_views_copied_from_train'), 'remove_redundant_first_inference_pass']
    if not run('git', '-C', str(DERIVED), 'status', '--short', '--untracked-files=no'):
        tanks_source = tanks_path.read_text()
        runner_source = runner_path.read_text()
        tanks_derived = replace_once(tanks_source, "            self.scans = ['Family', 'Horse','Playground', 'Francis',  'Train', 'Lighthouse', 'M60', 'Panther']\n", scene_text("            self.scans = ['@SCENE_TITLE@']  # GaugeLock isolated @SCENE_TITLE@ execution\n"), scene_text('restrict_intermediate_scene_to_@SCENE_LOWER@'), rows)
        runner_derived = replace_once(runner_source, "s_all = {'Family':2, 'Francis':4, 'Horse':2, 'Lighthouse':3, 'M60':2, 'Panther':2, 'Playground':3, 'Train':3}", scene_text("s_all = {'Family':2, 'Francis':4, 'Horse':2, 'Lighthouse':3, 'M60':2, 'Panther':2, 'Playground':3, 'Train':3, '@SCENE_TITLE@':3}"), scene_text('@SCENE_LOWER@_fusion_start_copied_from_train'), rows)
        runner_derived = replace_once(runner_derived, "conf_all = {'Family':0.35, 'Francis':0.5, 'Horse':0.2, 'Lighthouse':0.8, 'M60':0.4, 'Panther':0.3, 'Playground':0.3, 'Train':0.5}", scene_text("conf_all = {'Family':0.35, 'Francis':0.5, 'Horse':0.2, 'Lighthouse':0.8, 'M60':0.4, 'Panther':0.3, 'Playground':0.3, 'Train':0.5, '@SCENE_TITLE@':0.5}"), scene_text('@SCENE_LOWER@_confidence_copied_from_train'), rows)
        runner_derived = replace_once(runner_derived, "dist_all = {'Family':1/8, 'Francis':1/4, 'Horse':1/2, 'Lighthouse':1/4, 'M60':1/4, 'Panther':1/4, 'Playground':1/4, 'Train':1/4}", scene_text("dist_all = {'Family':1/8, 'Francis':1/4, 'Horse':1/2, 'Lighthouse':1/4, 'M60':1/4, 'Panther':1/4, 'Playground':1/4, 'Train':1/4, '@SCENE_TITLE@':1/4}"), scene_text('@SCENE_LOWER@_pixel_threshold_copied_from_train'), rows)
        runner_derived = replace_once(runner_derived, "rel_diff_all = {'Family':1/1500, 'Francis':1/1500, 'Horse':1/1000, 'Lighthouse':1/1000, 'M60':1/1600, 'Panther':1/1500, 'Playground':1/1600, 'Train':1/1600}", scene_text("rel_diff_all = {'Family':1/1500, 'Francis':1/1500, 'Horse':1/1000, 'Lighthouse':1/1000, 'M60':1/1600, 'Panther':1/1500, 'Playground':1/1600, 'Train':1/1600, '@SCENE_TITLE@':1/1600}"), scene_text('@SCENE_LOWER@_relative_depth_threshold_copied_from_train'), rows)
        runner_derived = replace_once(runner_derived, "fusion_view = {'Family':11, 'Francis':11, 'Horse':11, 'Lighthouse':11, 'M60':11, 'Panther':11, 'Playground':11, 'Train':11}", scene_text("fusion_view = {'Family':11, 'Francis':11, 'Horse':11, 'Lighthouse':11, 'M60':11, 'Panther':11, 'Playground':11, 'Train':11, '@SCENE_TITLE@':11}"), scene_text('@SCENE_LOWER@_fusion_views_copied_from_train'), rows)
        runner_derived = replace_once(runner_derived, '    save_scene_depth(testlist)\n    for scene in testlist:\n', '    # GaugeLock: omit redundant unmeasured pass; outputs are unchanged.\n    for scene in testlist:\n', 'remove_redundant_first_inference_pass', rows)
        tanks_path.write_text(tanks_derived)
        runner_path.write_text(runner_derived)
    tanks_derived = tanks_path.read_text()
    shape_safe_branch = scene_text("            if scan in ('Panther', 'Playground', 'Courtroom', '@SCENE_TITLE@'):\n")
    if shape_safe_branch not in tanks_derived:
        tanks_derived = replace_once(tanks_derived, '            if scan == \'Panther\' or scan == \'Playground\' or scan == "Courtroom":\n', shape_safe_branch, scene_text('@SCENE_LOWER@_shape_safe_mvs_scaling'), rows)
        tanks_path.write_text(tanks_derived)
    expected_changed = {'datasets/tanks.py', 'test_dypcd_tnt_inter.py'}
    changed = set(run('git', '-C', str(DERIVED), 'diff', '--name-only').splitlines())
    if changed != expected_changed:
        raise RuntimeError(f'unexpected derived changes: {sorted(changed)}')
    diff = subprocess.check_output(['git', '-C', str(DERIVED), 'diff', '--', *sorted(expected_changed)], text=True)
    required_fragments = [scene_text("self.scans = ['@SCENE_TITLE@']  # GaugeLock isolated @SCENE_TITLE@ execution"), scene_text("'@SCENE_TITLE@':0.5"), scene_text("'@SCENE_TITLE@':1/1600"), scene_text("if scan in ('Panther', 'Playground', 'Courtroom', '@SCENE_TITLE@')"), 'omit redundant unmeasured pass']
    if not all((fragment in diff for fragment in required_fragments)):
        raise RuntimeError('derived diff does not match the frozen patch')
    link_runtime_assets()
    derivation_root = MONOMVS_OUTPUT.parent / 'derivation'
    derivation_root.mkdir(parents=True, exist_ok=True)
    diff_path = derivation_root / 'MONOMVS_DERIVATION.diff'
    diff_path.write_text(diff)
    record = {'schema': scene_text('gaugelock.tnt_@SCENE_LOWER@.monomvs_derivation.v2'), 'official_source': str(SOURCE), 'derived_worktree': str(DERIVED), 'commit': COMMIT, 'verified_git_blobs': blobs, 'changed_files': sorted(changed), 'patches': [next((row for row in rows if row['name'] == name), {'name': name, 'state': 'existing'}) for name in patch_names], 'derived_sha256': {'datasets/tanks.py': sha256(tanks_path), 'test_dypcd_tnt_inter.py': sha256(runner_path)}, 'diff_sha256': sha256(diff_path), 'official_checkout_modified': bool(run('git', '-C', str(SOURCE), 'status', '--short', '--untracked-files=no')), 'scientific_changes': [], 'scene_compatibility_changes': [scene_text('scale @SCENE_TITLE@ inputs with MonoMVSNet scale_mvs_input(..., 1216, 896, base=64)'), 'scale camera intrinsics by the identical image-resize factors'], 'execution_only_changes': [scene_text('select @SCENE_TITLE@ instead of constructing all eight Intermediate scenes'), 'execute deterministic depth inference once instead of twice', scene_text('avoid TEED skip-shape mismatch on non-base-64 @SCENE_TITLE@ image dimensions')], 'fusion_policy': scene_text('@SCENE_TITLE@ uses the frozen Train-scene thresholds without @SCENE_TITLE@-GT tuning')}
    (derivation_root / 'MONOMVS_DERIVATION.json').write_text(json.dumps(record, indent=2) + '\n')
    print(json.dumps(record, indent=2))
    print('GAUGELOCK TnT MONOMVS DERIVATION: PASS')
if __name__ == '__main__':
    main()
