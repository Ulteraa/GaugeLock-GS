"""Load scene settings without importing torch or touching experiment outputs."""
from pathlib import Path
import json
import os

ROOT = Path(__file__).resolve().parent

def read_config(dataset, scene, method='nobirth', workspace='/workspace', runs_root=None):
    workspace = Path(workspace).expanduser().resolve()
    if dataset == 'dtu':
        if method != 'nobirth':
            raise ValueError('DTU main radius sweep supports method nobirth only')
        scan = int(str(scene).lower().removeprefix('scan'))
        available = json.loads((ROOT/'dtu/scenes.json').read_text())['available_scan_ids']
        if scan not in available:
            raise ValueError(f'Unsupported DTU scan {scan}; choose from {available}')
        return {'SCENE':f'scan{scan}', '_scene_title':f'Scan{scan}', 'SCAN':scan,
                'VIEW_COUNT':49, 'FIT_IDS':[i for i in range(49) if i % 8],
                'HELDOUT_IDS':list(range(0,49,8)), 'WORKSPACE':workspace,
                'SOURCE_ROOT':ROOT/'common', '_method':method}
    if dataset not in ('tnt','mipnerf360'):
        raise ValueError(f'Unknown dataset {dataset}')
    source = 'residualbirth.json' if method == 'residualbirth' else 'scenes.json'
    if method not in ('nobirth','residualbirth') or (dataset=='mipnerf360' and method!='nobirth'):
        raise ValueError(f'{dataset} has no shared implementation for method {method}')
    records=json.loads((ROOT/dataset/source).read_text())
    key=scene.lower()
    if key not in records:
        raise ValueError(f'{dataset}/{method}: choose scene from {list(records)}')
    record=records[key]
    old_root=record['EXPERIMENT_ROOT']['path']
    new_root=(Path(runs_root).expanduser().resolve()/dataset/key/method) if runs_root else None
    def decode(value):
        if isinstance(value,dict) and set(value)=={'path'}:
            p=Path(value['path'])
            if new_root is not None and p.is_relative_to(old_root):
                return new_root/p.relative_to(old_root)
            if p.is_relative_to('/workspace'):
                return workspace/p.relative_to('/workspace')
            return p
        if isinstance(value,dict):return {k:decode(v) for k,v in value.items()}
        if isinstance(value,list):return [decode(v) for v in value]
        return value
    result=decode(record)
    result['SOURCE_ROOT']=ROOT/'common'
    result['WORKSPACE']=workspace
    result['PYTHON']=Path(os.environ.get('GL_PYTHON',str(result['PYTHON'])))
    return result

def environment_config(dataset):
    if 'GL_SCENE' not in os.environ:
        raise RuntimeError('Select the scene through run.py or bootstrap.py first.')
    return read_config(dataset,os.environ['GL_SCENE'],os.environ.get('GL_METHOD','nobirth'),
                       os.environ.get('GL_WORKSPACE','/workspace'),os.environ.get('GL_RUNS_ROOT'))

def format_scene_text(text, config):
    scene=config['SCENE']
    mapping={'@SCENE_LOWER@':scene.lower(), '@SCENE_UPPER@':scene.upper(),
             '@SCENE_TITLE@':config['_scene_title'], '@VIEW_COUNT@':str(config['VIEW_COUNT']),
             '@FIT_COUNT@':str(len(config['FIT_IDS'])),
             '@TEST_COUNT@':str(len(config.get('HELDOUT_IDS',[]))),
             '@SCAN_PAD@':f"{config.get('SCAN',0):03d}"}
    for token,value in mapping.items():text=text.replace(token,value)
    if text == '/workspace' or text.startswith('/workspace/'):
        text = str(config['WORKSPACE']) + text[len('/workspace'):]
    return text
