# GaugeLock-GS code

`run.py` is the single entry point. It selects the dataset, scene and stage, and
reads the scene settings from each dataset's JSON files. The GaugeLock core
(anchors, bounded center offsets with exact projection, the surfel model and
renderer wrapper) is in `common/gaugelock/`. The per-dataset scripts are in
`dtu/`, `tnt/` and `mipnerf360/`.

| Dataset | Stages | Scenes and protocol |
| --- | --- | --- |
| DTU | prepare, anchors, train, mesh | 15 configured scans; 40K-step radius sweep; common TSDF meshes for the 7 scans in the paper |
| Tanks and Temples | prepare, anchors, train | Barn, Caterpillar, Courthouse, Ignatius, Meetingroom, Truck; NoBirth, 100K steps |
| Tanks and Temples | the same, with `--method residualbirth` | Ignatius only; ResidualBirth, 100K steps |
| Mip-NeRF 360 | prepare, anchors, train | bicycle, bonsai, counter, flowers, garden, kitchen, room, stump, treehill; dense-COLMAP anchors, NoBirth, 100K steps |

The runner was assembled from the per-scene scripts used for the paper's
experiments. It has been checked with the CPU tests and dry runs below; the GPU
runs have not been repeated through it.

## Inspect first

From the repository root, with Python 3.10 or later:

```bash
python3 code/run.py tnt --list-scenes
python3 code/run.py tnt --scene Truck --stage config
python3 code/run.py tnt --scene Truck --stage prepare --dry-run
python3 code/run.py mipnerf360 --scene bonsai --stage train --dry-run
python3 code/run.py dtu --scene 37 --stage mesh --dry-run
python3 -m unittest discover -s code/tests -v
```

Configuration, status and dry runs need only the standard library; the CPU tests
and anchor checks also need NumPy. A dry run prints the exact commands without
downloading data, writing outputs or starting a process.

## Environment and inputs

Paths default to a workspace at `/workspace`. Pass `--workspace /absolute/path`
to move datasets, external dependencies and outputs, and
`--python /absolute/path/to/python` to choose the training interpreter (default
`WORKSPACE/venvs/gaugelock-gs/bin/python`). Use the same options at every stage.

```bash
python3 code/run.py tnt --scene Truck --stage doctor
python3 code/run.py mipnerf360 --scene bonsai --stage doctor
```

The doctor stage checks imports and CUDA availability. It does not install
anything or check numerical results.

- **Training runtime:** CUDA-enabled PyTorch, the 2DGS surfel rasterizer,
  simple-knn, NumPy, SciPy, Pillow, Open3D and plyfile.
  `common/install_backend.sh` clones 2DGS at commit
  `335ad612f2e783a4e57b9cbc4d1e167bd599fc98` and builds the rasterizer and
  simple-knn into a virtual environment. It assumes a compatible CUDA/PyTorch
  build is already installed; set `GAUGELOCK_2DGS_SOURCE` and `GAUGELOCK_VENV`
  to change where it puts them. `common/requirements.txt` lists the pip packages
  it installs; it is not a complete lockfile.
- **DTU:** the official MVS data (`images/`, `cams/`, `pair.txt`) and all 49 IDR
  object masks (override the default locations with `--official-scan` and
  `--idr-scan`), plus MonoMVSNet with its `dtu/dtu_best.ckpt` checkpoint under
  `WORKSPACE/external/MonoMVSNet`.
- **Tanks and Temples:** the training-set scene images and COLMAP cameras (the
  runs in `results/` used the Gaussian Opacity Fields preprocessing), plus
  MonoMVSNet with its `bld_ft/bld_best.ckpt` checkpoint.
- **Mip-NeRF 360:** the prepare stage downloads each scene from a pinned revision
  of the `nvs-bench/mipnerf360` dataset on Hugging Face (needs `huggingface_hub`)
  and builds dense COLMAP geometry in a separate environment with
  `pycolmap-cuda12==3.13.0`, selected with `--colmap-python`.

No datasets or model checkpoints are included in this repository.

## Run stages

Check `--stage status` before each stage and run only the next missing one.
`--runs-root /absolute/path` writes Tanks and Temples and Mip-NeRF 360 outputs to
`DATASET/SCENE/METHOD`, and DTU training and mesh outputs to `dtu/scanN`, under
that folder; prepared data and external dependencies stay in the workspace.

```bash
python3 code/run.py dtu --scene 37 --stage prepare
python3 code/run.py dtu --scene 37 --stage anchors
python3 code/run.py dtu --scene 37 --stage train --rho 0.10
python3 code/run.py dtu --scene 37 --stage mesh --rho 0.10

python3 code/run.py tnt --scene Truck --stage prepare
python3 code/run.py tnt --scene Truck --stage train
python3 code/run.py tnt --scene Truck --stage status

python3 code/run.py tnt --scene Ignatius --method residualbirth --stage train
python3 code/run.py mipnerf360 --scene bonsai --stage prepare
python3 code/run.py mipnerf360 --scene bonsai --stage train
```

For Tanks and Temples and Mip-NeRF 360, `prepare` also builds the anchors; the
`anchors` stage rebuilds only the anchors.

- **DTU:** radii are `0`, `0.10`, `0.25` and `inf` millimetres, with 40K steps,
  seed 1, SH degree 1 and lambda-alpha 0. Preparation keeps the held-out views
  out of MVS pairing, and each scan writes its own `PREP_RESULT.json`. Completed
  preparations and training runs are reused. A partial DTU run must be cleaned up
  by hand or rerun under a fresh `--runs-root`; the DTU MVS driver refuses a
  non-empty output folder.
- **Tanks and Temples and Mip-NeRF 360:** training resumes from the latest
  checkpoint (`--resume auto`). Before training, the anchor check verifies the
  scene and split, file hashes, array shapes and the frozen-foreground /
  movable-background flags.
- **GPU:** pick an idle GPU with `CUDA_VISIBLE_DEVICES`. The runner refuses a GPU
  that other processes are using unless `GAUGELOCK_ALLOW_SHARED_GPU=1` is set.

The other DTU scripts in `dtu/` (ablations, aggregation, exports) keep their own
command-line options and default paths. Run them through the `script` stage:

```bash
python3 code/run.py dtu --scene 37 --stage script --script export_alpha40k_final.py -- --help
```

## Scope

- The Tanks and Temples and Mip-NeRF 360 settings match the protocol constants
  of the original per-scene runs (each run's `protocol.py` is in `results/`). The
  only renamed key is `MATCHED_ALL<n>_STEP`, now `MATCHED_RECONSTRUCTION_STEP`.
  Added defaults make the topology-gate and dense-cloud checks explicit.
- Mip-NeRF 360 scenes share the Bonsai v4.2 implementation, including its dense
  COLMAP and resume fixes; Tanks and Temples NoBirth scenes share the Truck
  implementation. Scene names and view counts are parameters; the RGB scaling
  constants are unchanged. Tanks and Temples keeps three anchor policies: legacy
  voxel (Barn), int64 (Caterpillar, Courthouse) and robust (Ignatius,
  Meetingroom, Truck). Ignatius ResidualBirth keeps its own movable model and
  birth logic. Whether the shared implementations reproduce each scene's
  original GPU results has not been tested.
- The Tanks and Temples Train warm-start study, which selected the NoBirth
  variant, ran from separate scripts that are not included. Some DTU scripts,
  such as the 2DGS-baseline branch of `dtu/common_mesh.py`, also expect outputs
  and helper code from the original experiment folders.
- Tanks and Temples and Mip-NeRF 360 runs export the fixed anchors as PLY files.
  The qualitative Poisson meshes in the paper were made with separate scripts
  that are not included; only DTU has a mesh stage (the common TSDF extractor).
- DTU uses a 42/7 split: MVS anchors and fitting use 42 views, and 7 views are
  held out. Tanks and Temples RGB metrics are computed on the fitted views.
  Mip-NeRF 360 RGB metrics use held-out views, but its geometry comes from all
  views (transductive). The paper's supplement explains how to read these results.
