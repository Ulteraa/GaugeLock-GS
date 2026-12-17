"""CPU tests for scene selection, launch wiring, and input isolation."""
from pathlib import Path
import ast
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from runtime_config import read_config, format_scene_text
from run import main, parser, command_plan
from check_inputs import check, sha
import numpy as np


class SharedRunnerTests(unittest.TestCase):
    def test_scene_splits(self):
        expected = {'bicycle':194,'bonsai':292,'counter':240,'flowers':173,
                    'garden':185,'kitchen':279,'room':311,'stump':125,'treehill':141}
        for scene, n in expected.items():
            c = read_config('mipnerf360', scene)
            self.assertEqual(c['VIEW_COUNT'], n)
            self.assertEqual(c['HELDOUT_IDS'], list(range(0,n,8)))
            self.assertEqual(c['FIT_IDS'], [i for i in range(n) if i%8])
            self.assertTrue(c['TRANSDUCTIVE_GEOMETRY'])
            self.assertFalse(c['HELDOUT_NVS_CLAIM'])
        for scene, n in {'barn':410,'caterpillar':383,'courthouse':1106,
                         'ignatius':263,'meetingroom':371,'truck':251}.items():
            c = read_config('tnt',scene)
            self.assertEqual(c['FIT_IDS'], list(range(n)))
        c = read_config('dtu','Scan37')
        self.assertEqual(len(c['FIT_IDS']),42)
        self.assertEqual(c['HELDOUT_IDS'],[0,8,16,24,32,40,48])

    def test_workspace_and_output_isolation(self):
        c = read_config('tnt','Truck', workspace='/tmp/gl-test-work', runs_root='/tmp/gl-test-runs')
        self.assertEqual(c['EXPERIMENT_ROOT'],Path('/tmp/gl-test-runs/tnt/truck/nobirth'))
        self.assertTrue(c['RUN_OUTPUT'].is_relative_to(c['EXPERIMENT_ROOT']))
        self.assertTrue(c['MONOMVS_SOURCE'].is_relative_to('/tmp/gl-test-work'))
        self.assertEqual(c['SOURCE_ROOT'],ROOT/'common')
        d = read_config('dtu','scan37',workspace='/tmp/gl-test-work')
        self.assertEqual(format_scene_text('/workspace/data/stl@SCAN_PAD@.ply',d),'/tmp/gl-test-work/data/stl037.ply')
        self.assertEqual(format_scene_text('@SCENE_TITLE@: @FIT_COUNT@/@TEST_COUNT@',d),'Scan37: 42/7')

    def test_unsupported_profiles_fail(self):
        for ds, scene, method in [('dtu','1','nobirth'),('dtu','24','residualbirth'),
                                 ('tnt','Train','nobirth'),('tnt','Truck','residualbirth'),
                                 ('mipnerf360','bonsai','residualbirth')]:
            with self.assertRaises(ValueError):read_config(ds,scene,method)

    def test_protocol_imports_resolve_for_selected_modules(self):
        for ds, record in [('tnt','scenes.json'),('tnt','residualbirth.json'),('mipnerf360','scenes.json')]:
            for scene in json.loads((ROOT/ds/record).read_text()):
                method = 'residualbirth' if record=='residualbirth.json' else 'nobirth'
                c = read_config(ds,scene,method)
                for path in (ROOT/ds).glob('*.py'):
                    if ds=='tnt':
                        if method=='nobirth' and path.name in ('train_residualbirth.py','free_residual.py','residual_births.py'):continue
                        if path.name.startswith('prepare_anchors_') and path.stem!='prepare_anchors_'+c['_anchor_policy']:continue
                    for node in ast.walk(ast.parse(path.read_text())):
                        if isinstance(node,ast.ImportFrom) and node.module=='protocol':
                            self.assertFalse({a.name for a in node.names}-set(c)-{'scene_text'},(scene,path.name))

    def test_dry_runs_all_scenes_do_not_write(self):
        with tempfile.TemporaryDirectory() as tmp:
            for ds in ('dtu','tnt','mipnerf360'):
                records=json.loads((ROOT/ds/'scenes.json').read_text())
                scenes=records['available_scan_ids'] if ds=='dtu' else records.keys()
                for scene in scenes:
                    for stage in ('prepare','anchors','train'):
                        with contextlib.redirect_stdout(io.StringIO()),contextlib.redirect_stderr(io.StringIO()):
                            self.assertEqual(main([ds,'--scene',str(scene),'--stage',stage,
                                                   '--workspace',tmp,'--runs-root',tmp+'/runs','--dry-run']),0,(ds,scene,stage))
            self.assertEqual(list(Path(tmp).iterdir()),[])

    def test_dtu_mesh_arguments_match_destination_parser(self):
        a=parser().parse_args(['dtu','--scene','37','--stage','mesh','--workspace','/tmp/gl-mesh'])
        cmd=command_plan(a)[0]
        flags={n.args[0].value for n in ast.walk(ast.parse((ROOT/'dtu/common_mesh.py').read_text()))
               if isinstance(n,ast.Call) and isinstance(n.func,ast.Attribute) and n.func.attr=='add_argument'
               and n.args and isinstance(n.args[0],ast.Constant)}
        args=cmd[cmd.index('--')+1:]
        self.assertTrue({x for x in args if x.startswith('--')}<=flags)
        self.assertEqual(args[args.index('--run')+1],'/tmp/gl-mesh/gaugelock_multiscan/scan37/fixed_r0')

    def test_dtu_prepare_filters_heldout_and_resumes(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp);src=base/'official';idr=base/'idr';out=base/'prepared'
            (src/'images').mkdir(parents=True);(src/'cams').mkdir();(idr/'mask').mkdir(parents=True)
            pairs=['49']
            for i in range(49):
                camera=f'extrinsic\n1 0 0 {i}\n0 1 0 0\n0 0 1 0\n0 0 0 1\n'
                (src/'cams'/f'{i:08d}_cam.txt').write_text(camera)
                (idr/'mask'/f'{i:03d}.png').write_bytes(b'fixture')
                others=[j for j in range(49) if j!=i]
                pairs.extend([str(i),'48 '+' '.join(f'{j} 1' for j in others)])
            (src/'pair.txt').write_text('\n'.join(pairs)+'\n')
            cmd=[sys.executable,str(ROOT/'bootstrap.py'),'--dataset','dtu','--scene','37','--script','prepare_train42.py','--',
                 '--official-scan',str(src),'--idr-scan',str(idr),'--output-root',str(out)]
            first=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(first.returncode,0,first.stderr)
            record=out/'scan37/PREP_RESULT.json';before=record.read_bytes()
            lines=(out/'scan37/pair.txt').read_text().splitlines()
            allowed=set(read_config('dtu','37')['FIT_IDS'])
            self.assertEqual(int(lines[0]),42)
            for i in range(1,len(lines),2):
                self.assertIn(int(lines[i]),allowed)
                self.assertTrue(set(map(int,lines[i+1].split()[1::2]))<=allowed)
            again=subprocess.run(cmd,capture_output=True,text=True)
            self.assertEqual(again.returncode,0,again.stderr)
            self.assertIn('Already prepared',again.stdout)
            self.assertEqual(record.read_bytes(),before)
            # A different scene cannot overwrite this scene's record.
            changed=cmd.copy();changed[changed.index('--scene')+1]='40'
            self.assertEqual(subprocess.run(changed,capture_output=True).returncode,0)
            self.assertEqual(record.read_bytes(),before)
            (idr/'mask/000.png').unlink()
            changed[changed.index('--scene')+1]='55'
            self.assertNotEqual(subprocess.run(changed,capture_output=True).returncode,0)
            self.assertFalse((out/'scan55').exists())

    def test_anchor_guard_checks_hash_scene_and_freeze(self):
        with tempfile.TemporaryDirectory() as tmp:
            base=Path(tmp)
            c=read_config('mipnerf360','bonsai')
            for key in ('FOREGROUND_ANCHORS','BACKGROUND_SEEDS','ANCHOR_LOCK','ANCHOR_RESULT'):
                c[key]=base/(key+'.npz' if key.endswith(('ANCHORS','SEEDS')) else key+'.json')
            c['PREPARED_SCENE']=base
            for key in ('FOREGROUND_ANCHORS','BACKGROUND_SEEDS'):
                np.savez(c[key],xyz=np.ones((2,3)),rgb=np.ones((2,3)),normal=np.ones((2,3)),frozen=key=='FOREGROUND_ANCHORS')
            lock=dict(status='frozen',scene=c['SCENE'],view_count=c['VIEW_COUNT'],fit_ids=c['FIT_IDS'],heldout_ids=c['HELDOUT_IDS'],
                      foreground_sha256=sha(c['FOREGROUND_ANCHORS']),background_seed_sha256=sha(c['BACKGROUND_SEEDS']),
                      foreground_count=2,background_seed_count=2,foreground_centers_trainable=False)
            c['ANCHOR_LOCK'].write_text(json.dumps(lock))
            c['ANCHOR_RESULT'].write_text(json.dumps(dict(status='pass',scene=c['SCENE'])))
            (base/'PREPARATION.json').write_text(json.dumps(dict(status='pass',view_count=c['VIEW_COUNT'])))
            self.assertEqual(check(c),[])
            lock['fit_ids']=[0];c['ANCHOR_LOCK'].write_text(json.dumps(lock))
            self.assertIn('Anchor lock fitting split mismatch',check(c))
            lock['fit_ids']=c['FIT_IDS'];c['ANCHOR_LOCK'].write_text(json.dumps(lock))
            np.savez(c['FOREGROUND_ANCHORS'],xyz=np.ones((2,3)),rgb=np.ones((2,3)),normal=np.ones((2,3)),frozen=False)
            errors=check(c)
            self.assertIn('Hash mismatch: FOREGROUND_ANCHORS',errors)
            self.assertIn('FOREGROUND_ANCHORS has wrong frozen flag',errors)


if __name__=='__main__':unittest.main()
