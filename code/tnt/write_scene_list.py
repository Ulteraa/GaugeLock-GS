from protocol import SCENE, EXPERIMENT_ROOT
EXPERIMENT_ROOT.mkdir(parents=True,exist_ok=True)
path=EXPERIMENT_ROOT/'scene_list.txt'
text=SCENE+'\n'
if path.exists() and path.read_text()!=text:
    raise RuntimeError(f'Existing scene list differs: {path}')
path.write_text(text)
print(path)
