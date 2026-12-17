# GaugeLock TnT Meetingroom NoBirth 100K v1

This package transfers the selected GaugeLock strategy from the TnT `Train`
study to the TnT TrainingSet `Meetingroom` scene. It is a fresh, scene-independent
run—not a reuse of the Train-scene v5 checkpoint.

The capacity-matched Train control selected NoBirth: at 100K it reached
24.7389 dB versus 24.6762 dB for ResidualBirth v8, while using less peak CUDA
memory and less runtime. The SSIM difference favored v8 by only 0.0013. This
package therefore transfers the simpler matched NoBirth strategy.

## Frozen design

| Component | Meetingroom v1 protocol |
| --- | --- |
| RGB/camera source | GOF-preprocessed TnT `TrainingSet/Meetingroom` |
| Views | all 371 images for MonoMVS geometry, fitting, and evaluation |
| Trusted geometry | fresh MonoMVSNet fused foreground anchors |
| Robust geometry preparation | discard only the farthest 0.1% of downsampled MonoMVS points; use a 99.5%-radius shell reference |
| Trusted center motion | exactly disabled (`rho=0`) |
| Trusted trainable values | SH3, opacity, scale, in-plane rotation |
| Free/background initialization | fresh far-field shell from all Meetingroom RGB views |
| Free/background freedom | center, SH3, opacity, anisotropic scale, rotation |
| Online topology | clone/split/prune, steps 500–50K every 250 |
| Early execution guard | stop at 5K if no background clone/split has occurred |
| Residual-derived births | disabled initially and online |
| Free/background cap | 2.5M |
| Optimization | 100K steps |
| Reported appearance metric | all-371 training-view reconstruction PSNR/SSIM |
| Geometry export | fixed MonoMVS anchor-only PLY for MeshLab |

The all-371 metric is not held-out novel-view synthesis. It is comparable in
scope to an all-image reconstruction table only. The MonoMVS fusion settings
for Meetingroom are copied from the frozen `Train` setting and are not tuned against
Meetingroom ground truth. Meetingroom is not one of MonoMVSNet's official Intermediate or
Advanced benchmark scenes, so this is a documented custom-scene application.
Meetingroom images are passed through MonoMVSNet's existing intrinsics-aware
`scale_mvs_input(..., 1216, 896, base=64)` path. This keeps both axes compatible
with TEED's multiscale concatenation while applying the same resize factors to
the camera intrinsics.

## Required existing runtime

- `/workspace/data/TanksAndTemples/TNT_GOF/TrainingSet/Meetingroom`
- `/workspace/external/MonoMVSNet` at commit
  `04858189f0f69b9299750a7c5d2fd168c64086e7`
- MonoMVSNet assets and `checkpoints/bld_ft/bld_best.ckpt`
- `/workspace/gaugelock_gs_scan24`
- `/workspace/venvs/gaugelock-gs/bin/python`
- GPU with at least 40 GB VRAM

The standard `TNT_GOF.zip` copy contains 371 registered Meetingroom images.
The data preflight checks this count against both the RGB directory and the
COLMAP model and stops before MonoMVS if the local dataset differs.

## Install

```bash
cd /workspace

python3 -m zipfile -e \
  /workspace/GaugeLock_TnT_Meetingroom_NoBirth100K_v1.zip \
  /workspace

bash /workspace/GaugeLock_TnT_Meetingroom_NoBirth100K_v1/install.sh
```

## Stage 1: prepare Meetingroom geometry

Run this interactively. It converts the undistorted COLMAP model to the MVS
layout, creates a clean derived MonoMVSNet worktree, reconstructs Meetingroom, and
freezes the GaugeLock foreground/free seed archives.

Do not run this stage on the same GPU while Courthouse or another training job
is active. The launcher checks for an existing CUDA process and stops before
MonoMVS to prevent memory contention.

```bash
cd /workspace/gaugelock_tnt_meetingroom_nobirth_100k_v1
bash run_prepare.sh 2>&1 | tee /workspace/logs/gaugelock_tnt_meetingroom_nobirth_prepare_v1.log
```

Preparation is idempotent after a fully validated stage and refuses to
overwrite incomplete or incompatible outputs.

The anchor downsampler uses Open3D within its signed-index range and a
deterministic 64-bit voxel grid below that limit, preserving the frozen
1.8M–2.2M capacity for Meetingroom's fused cloud. A completed
`Meetingroom.ply` is reused when an earlier preparation stopped at this stage.
The scene-independent robust-radius policy prevents a tiny number of MonoMVS
outliers from inflating the far-field sphere, which would otherwise suppress
background screen-space gradients. Preparation records and validates the
outlier count, robust radius, camera radius, and shell-radius/scene-extent ratio.

## Stage 2: run 100K optimization

Run this job alone on the selected GPU. The launcher refuses to start when it
detects another CUDA process, preventing the concurrent-process OOM that
interrupted Barn. It also enables PyTorch's expandable CUDA allocator.

```bash
cd /workspace/gaugelock_tnt_meetingroom_nobirth_100k_v1

nohup setsid bash run_reconstruction.sh \
  > /workspace/logs/gaugelock_tnt_meetingroom_nobirth_100k_v1.log \
  2>&1 < /dev/null &

echo $! | tee /workspace/logs/gaugelock_tnt_meetingroom_nobirth_100k_v1.pid
```

Monitor:

```bash
tail -F /workspace/logs/gaugelock_tnt_meetingroom_nobirth_100k_v1.log
```

The run resumes automatically from `checkpoints/latest.pt`, saved atomically at
5K, 10K, 20K, 40K, 60K, 80K, and 100K.
At step 5K it also requires at least one real background clone/split event. A
failed gate stops immediately instead of consuming the full 100K budget with a
nonfunctional topology schedule.

The 100K result remains the primary predeclared endpoint. The all-view 80K
record is retained as a secondary convergence diagnostic; it must not replace
100K post hoc merely because its training-view PSNR happens to be larger.

## Main outputs

```text
/workspace/gaugelock_tnt_meetingroom_nobirth_100k_v1/
  anchors/Meetingroom/
    anchors_frozen.npz
    background_free_seeds.npz
    PROTOCOL_LOCK.json
  runs/Meetingroom/nobirth_all371_100k/
    RUN_RESULT.json
    ANCHOR_ONLY_GEOMETRY.json
    geometry/Meetingroom_trusted_anchors_fixed.ply
    metrics/ALL371_TRAINING_RECONSTRUCTION.json
    metrics/ALL371_TRAINING_RECONSTRUCTION_080000.json
    checkpoints/latest.pt
```

Open `Meetingroom_trusted_anchors_fixed.ply` in MeshLab for the exact geometry that was
kept fixed during the complete optimization. The movable background population
is deliberately excluded from this geometry export. The PLY is written to the run's
output folder; it is not included in this repository.
