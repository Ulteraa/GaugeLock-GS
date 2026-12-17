"""Run the original shape-safe MonoMVS recipe using the selected scene."""
import subprocess
import sys
from protocol import MONOMVS_DERIVED, MONOMVS_OUTPUT, MONOMVS_PLY, MONOMVS_CHECKPOINT, PREPARED_ROOT, EXPERIMENT_ROOT, SCENE

def main():
    if MONOMVS_PLY.is_file() and MONOMVS_PLY.stat().st_size>0:
        print(f'Existing fused cloud: {MONOMVS_PLY}');return
    if MONOMVS_OUTPUT.exists() and any(MONOMVS_OUTPUT.iterdir()):
        raise RuntimeError(f'Incomplete MonoMVS output requires explicit recovery: {MONOMVS_OUTPUT}')
    if not MONOMVS_CHECKPOINT.is_file():raise FileNotFoundError(MONOMVS_CHECKPOINT)
    EXPERIMENT_ROOT.mkdir(parents=True,exist_ok=True)
    testlist=EXPERIMENT_ROOT/'scene_list.txt'
    if testlist.exists() and testlist.read_text()!=SCENE+'\n':raise RuntimeError('Scene list mismatch')
    testlist.write_text(SCENE+'\n')
    MONOMVS_OUTPUT.mkdir(parents=True,exist_ok=True)
    command=[sys.executable,'test_dypcd_tnt_inter.py','--dataset','tanks','--batch_size','1',
             '--testpath',str(PREPARED_ROOT/'intermediate'),'--testlist',str(testlist),
             '--loadckpt',str(MONOMVS_CHECKPOINT),'--interval_scale','1.06','--outdir',str(MONOMVS_OUTPUT),
             '--ndepths','8,8,4,4','--depth_inter_r','0.5,0.5,0.5,0.5','--num_view','21','--num_worker','2',
             '--group_cor','--attn_temp','2','--inverse_depth']
    with (MONOMVS_OUTPUT/'monomvs.log').open('a') as log:
        proc=subprocess.Popen(command,cwd=MONOMVS_DERIVED,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        for line in proc.stdout:sys.stdout.write(line);log.write(line);log.flush()
        if proc.wait():raise RuntimeError(f'MonoMVS failed; see {MONOMVS_OUTPUT}/monomvs.log')
    if not MONOMVS_PLY.is_file() or MONOMVS_PLY.stat().st_size==0:raise RuntimeError('MonoMVS did not create a fused cloud')
if __name__=='__main__':main()
