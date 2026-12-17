# GaugeLock TnT Barn NoBirth 100K v1

This package transfers the selected GaugeLock strategy from the TnT `Train`
study to the TnT TrainingSet `Barn` scene. It is a fresh, scene-independent
run—not a reuse of the Train-scene v5 checkpoint.

## Frozen design

| Component | Barn v1 protocol |
| --- | --- |
| RGB/camera source | GOF-preprocessed TnT `TrainingSet/Barn` |
| Views | all 410 images for MonoMVS geometry, fitting, and evaluation |
| Trusted geometry | fresh MonoMVSNet fused foreground anchors |
| Trusted center motion | exactly disabled (`rho=0`) |
| Trusted trainable values | SH3, opacity, scale, in-plane rotation |
| Free/background initialization | fresh far-field shell from all Barn RGB views |
| Free/background freedom | center, SH3, opacity, anisotropic scale, rotation |
| Online topology | clone/split/prune, steps 500–50K every 250 |
| Residual-derived births | disabled initially and online |
| Free/background cap | 2.5M |
| Optimization | 100K steps |
| Reported appearance metric | all-410 training-view reconstruction PSNR/SSIM |
| Geometry export | fixed MonoMVS anchor-only PLY for MeshLab |

The all-410 metric is not held-out novel-view synthesis. It is comparable in
scope to an all-image reconstruction table only. The MonoMVS fusion settings
for Barn are copied from the frozen `Train` setting and are not tuned against
Barn ground truth. Barn is not one of MonoMVSNet's official Intermediate or
Advanced benchmark scenes, so this is a documented custom-scene application.
Barn images are passed through MonoMVSNet's existing intrinsics-aware
`scale_mvs_input(..., 1216, 896, base=64)` path. This keeps both axes compatible
with TEED's multiscale concatenation while applying the same resize factors to
the camera intrinsics.

## Required existing runtime

- `/workspace/data/TanksAndTemples/TNT_GOF/TrainingSet/Barn`
- `/workspace/external/MonoMVSNet` at commit
  `04858189f0f69b9299750a7c5d2fd168c64086e7`
- MonoMVSNet assets and `checkpoints/bld_ft/bld_best.ckpt`
- `/workspace/gaugelock_gs_scan24`
- `/workspace/venvs/gaugelock-gs/bin/python`
- GPU with at least 40 GB VRAM

## Install

```bash
cd /workspace

python3 -m zipfile -e \
  /workspace/GaugeLock_TnT_Barn_NoBirth100K_v1.zip \
  /workspace

bash /workspace/GaugeLock_TnT_Barn_NoBirth100K_v1/install.sh
```

## Stage 1: prepare Barn geometry

Run this interactively. It converts the undistorted COLMAP model to the MVS
layout, creates a clean derived MonoMVSNet worktree, reconstructs Barn, and
freezes the GaugeLock foreground/free seed archives.

```bash
cd /workspace/gaugelock_tnt_barn_nobirth_100k_v1
bash run_prepare.sh 2>&1 | tee /workspace/logs/gaugelock_tnt_barn_prepare_v1.log
```

Preparation is idempotent after a fully validated stage. It refuses to
overwrite incomplete or incompatible outputs.

## Stage 2: run 100K optimization

```bash
cd /workspace/gaugelock_tnt_barn_nobirth_100k_v1

nohup setsid bash run_reconstruction.sh \
  > /workspace/logs/gaugelock_tnt_barn_nobirth_100k_v1.log \
  2>&1 < /dev/null &

echo $! | tee /workspace/logs/gaugelock_tnt_barn_nobirth_100k_v1.pid
```

Monitor:

```bash
tail -F /workspace/logs/gaugelock_tnt_barn_nobirth_100k_v1.log
```

The run resumes automatically from `checkpoints/latest.pt`, saved atomically at
5K, 10K, 20K, 40K, 60K, 80K, and 100K.

## Main outputs

```text
/workspace/gaugelock_tnt_barn_nobirth_100k_v1/
  anchors/Barn/
    anchors_frozen.npz
    background_free_seeds.npz
    PROTOCOL_LOCK.json
  runs/Barn/nobirth_all410_100k/
    RUN_RESULT.json
    ANCHOR_ONLY_GEOMETRY.json
    geometry/Barn_trusted_anchors_fixed.ply
    metrics/ALL410_TRAINING_RECONSTRUCTION.json
    metrics/ALL410_TRAINING_RECONSTRUCTION_080000.json
    checkpoints/latest.pt
```

Open `Barn_trusted_anchors_fixed.ply` in MeshLab for the exact geometry that was
kept fixed during the complete optimization. The movable background population
is deliberately excluded from this geometry export.

If the previously started Local-UV process reports `Done`, inspect its separate
log before interpreting that run:

```bash
tail -n 100 /workspace/logs/gaugelock_tnt_localuv_background_100k_v1.log
```
