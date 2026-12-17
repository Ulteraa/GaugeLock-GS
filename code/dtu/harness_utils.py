from __future__ import annotations
import hashlib, json
from pathlib import Path

STANDARD_SCANS = [24,37,40,55,63,65,69,83,97,105,106,110,114,118,122]
PHASE_A = [37,40,55,63,65,69,83]
PHASE_B = [97,105,106,110,114,118,122]
HELDOUT = [0,8,16,24,32,40,48]
TRAIN = [i for i in range(49) if i not in HELDOUT]

def parse_scans(text):
    if isinstance(text,(list,tuple)):
        return [int(x) for x in text]
    t=str(text).strip().lower()
    if t in ("standard","all15"): return STANDARD_SCANS.copy()
    if t in ("phasea","phase_a"): return PHASE_A.copy()
    if t in ("phaseb","phase_b"): return PHASE_B.copy()
    out=[]
    for x in t.split(","):
        x=x.strip()
        if x: out.append(int(x.replace("scan","")))
    return out

def sha256_file(path: Path, chunk=8<<20):
    h=hashlib.sha256()
    with Path(path).open("rb") as f:
        while True:
            b=f.read(chunk)
            if not b: break
            h.update(b)
    return h.hexdigest()

def load_json(path):
    return json.loads(Path(path).read_text())

def write_json(path,obj):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True)
    p.write_text(json.dumps(obj,indent=2)+"\n")

def status_complete(path):
    p=Path(path)
    if not p.is_file(): return False
    try: return load_json(p).get("status")=="complete"
    except Exception: return False

def find_first(root: Path, patterns):
    root=Path(root)
    for pat in patterns:
        xs=sorted(root.rglob(pat))
        if xs: return xs[0]
    return None

def read_env(path):
    d={}; p=Path(path)
    if not p.is_file(): return d
    for line in p.read_text().splitlines():
        line=line.strip()
        if not line or line.startswith("#") or "=" not in line: continue
        k,v=line.split("=",1)
        d[k.strip()]=v.strip().strip('"').strip("'")
    return d
