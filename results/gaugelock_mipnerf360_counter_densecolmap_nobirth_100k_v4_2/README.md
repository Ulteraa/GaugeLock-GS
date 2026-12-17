# GaugeLock Mip-NeRF 360 Counter DenseCOLMAP NoBirth100K v4.2

This package runs the selected GaugeLock NoBirth 100K protocol on Counter using
an actual COLMAP dense fused point cloud. It does not use MonoMVSNet or Poisson
mesh vertices.

## Frozen scientific scope

- 240 registered Counter images.
- 210 fit images: sorted-image indices whose zero-based index is not divisible by 8.
- 30 held-out images: every eighth sorted image.
- Dense geometry is rebuilt from all 240 official images/cameras with CUDA
  `pycolmap.undistort_images`, `patch_match_stereo`, and `stereo_fusion`.
- A frozen 1,000,000-vertex integrity floor rejects incomplete dense fusion;
  this guard does not alter the point cloud.
- The selected `dense/fused.ply` centers are locked exactly.
- Held-out RGB is excluded from GaugeLock optimization and far-field seed
  creation, but the full-scene sparse/dense COLMAP geometry is transductive.
  The primary metric is not labelled strict leakage-free NVS.
- No residual births; movable background topology uses clone/split/prune with a
  shared 2.5M cap and the frozen 500--50K schedule.

The official RGB/camera data are pinned to Hugging Face dataset
`nvs-bench/mipnerf360` commit
`2e0758f7f5d2bf82d5a29c795d3cbfb64af35474`.
That pinned repository stores its already-downsampled indoor benchmark RGB
under `counter/images/`. These images correspond to the conventional 2x indoor
evaluation scale. Version 4.2 uses them directly and does not apply another
downsample. Sparse intrinsics and 2D observations are scaled to the actual
downloaded image dimensions before dense reconstruction.

## Requirements

- `/workspace/venvs/gaugelock-gs/bin/python`
- `/workspace/gaugelock_gs_scan24/gaugelock`
- Internet access for the pinned CUDA-enabled `pycolmap-cuda12==3.13.0` wheel
- One idle GPU for dense preparation and one idle GPU for training

## Install and prepare

```bash
cd /workspace
python3 -m zipfile -e \
  GaugeLock_MipNeRF360_Counter_DenseCOLMAP_NoBirth100K_v4_2.zip \
  /workspace
bash /workspace/GaugeLock_MipNeRF360_Counter_DenseCOLMAP_NoBirth100K_v4_2/install.sh

cd /workspace/gaugelock_mipnerf360_counter_densecolmap_nobirth_100k_v4_2
bash run_prepare.sh 2>&1 | \
  tee /workspace/logs/gaugelock_mipnerf360_counter_densecolmap_nobirth_prepare_v4_2.log
```

Dense COLMAP preparation reuses a complete set of geometric PatchMatch depth
maps if fusion is interrupted, avoiding another expensive PatchMatch pass.
Do not run it while another training job is using the GPU.

## Train

```bash
cd /workspace/gaugelock_mipnerf360_counter_densecolmap_nobirth_100k_v4_2
nohup setsid bash run_reconstruction.sh \
  > /workspace/logs/gaugelock_mipnerf360_counter_densecolmap_nobirth_100k_v4_2.log \
  2>&1 < /dev/null &
echo $! | tee /workspace/logs/gaugelock_mipnerf360_counter_densecolmap_nobirth_100k_v4_2.pid
tail -F /workspace/logs/gaugelock_mipnerf360_counter_densecolmap_nobirth_100k_v4_2.log
```

Training automatically resumes from `checkpoints/latest.pt`.
