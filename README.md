# GaugeLock-GS

Code for **GaugeLock-GS: Certifying and Pricing Geometric Tolerances in Gaussian
Splatting**.

Fariborz Taherkhani (work done while at Carnegie Mellon University)

Paper: arXiv link coming soon.

![GaugeLock-GS overview](assets/overview.png)

Gaussian splatting is often fitted on top of geometry measured independently,
for example by multi-view stereo (MVS). Photometric optimization improves the
images partly by moving that geometry, and the drift does not show up in image
metrics. GaugeLock-GS ties every tangent surfel to a persistent anchor $x_i$
and, after every optimizer update, projects its center offset exactly onto a
ball of radius $\rho$:

$$\mu_i = x_i + \Delta x_i, \qquad \lVert \Delta x_i \rVert_2 \le \rho.$$

One radius spans exact locking ($\rho = 0$), bounded refinement and
unconstrained fitting ($\rho = \infty$). The paper analyzes what this hard
tolerance certifies for rendered geometry and what it costs in image quality.
On seven DTU scenes, unconstrained centers gain 0.65 dB of held-out PSNR over
exact locking but raise center-support error by 75% and common-extractor mesh
error by 22%. A 0.10 mm tolerance buys 12% of that PSNR gain for 2% of the
support cost.

## Repository layout

| Path | Contents |
| --- | --- |
| `code/run.py` | Entry point: one command per dataset, scene and stage |
| `code/common/gaugelock/` | GaugeLock core: anchors, bounded offsets with exact projection, surfel model, renderer wrapper, metrics |
| `code/dtu/`, `code/tnt/`, `code/mipnerf360/` | Preparation, training and evaluation scripts, with scene settings in JSON |
| `code/tests/` | CPU tests for the runner |
| `results/` | Records of the Tanks and Temples and Mip-NeRF 360 runs in the paper's supplement |

## Setup

You need Linux, an NVIDIA GPU with CUDA, Python 3.10 or later, and a
CUDA-enabled PyTorch build.

```bash
git clone https://github.com/Ulteraa/GaugeLock-GS.git
cd GaugeLock-GS
bash code/common/install_backend.sh
```

`install_backend.sh` clones [2DGS](https://github.com/hbb1/2d-gaussian-splatting)
at a pinned commit and builds its surfel rasterizer and simple-knn into a
virtual environment that reuses the installed PyTorch. Anchor preparation also
needs MonoMVSNet for DTU and Tanks and Temples, and a separate `pycolmap-cuda12`
environment for Mip-NeRF 360. [code/README.md](code/README.md) lists every
dependency, the dataset inputs and the default paths.

## Usage

Add `--dry-run` to any command to print the exact commands it would run,
without running them:

```bash
python3 code/run.py tnt --list-scenes
python3 code/run.py tnt --scene Truck --stage prepare --dry-run
```

Then run the stages in order, for example:

```bash
python3 code/run.py dtu --scene 37 --stage prepare
python3 code/run.py dtu --scene 37 --stage anchors
python3 code/run.py dtu --scene 37 --stage train --rho 0.10
python3 code/run.py dtu --scene 37 --stage mesh --rho 0.10

python3 code/run.py tnt --scene Truck --stage prepare
python3 code/run.py tnt --scene Truck --stage train

python3 code/run.py mipnerf360 --scene bonsai --stage prepare
python3 code/run.py mipnerf360 --scene bonsai --stage train
```

`--rho` sets the DTU tolerance radius in millimetres (`0`, `0.10`, `0.25` or
`inf`). See [code/README.md](code/README.md) for all options.

## Results

[`results/`](results/) holds the records of the 13 Tanks and Temples and
Mip-NeRF 360 runs in the paper's supplement (12 accepted runs and the failed
Courthouse run): protocols, settings, metrics and training logs. See
[results/README.md](results/README.md).

## Citation

```bibtex
@misc{taherkhani2026gaugelock,
  title  = {{GaugeLock-GS}: Certifying and Pricing Geometric Tolerances in Gaussian Splatting},
  author = {Taherkhani, Fariborz},
  year   = {2026},
  note   = {arXiv preprint}
}
```

## License

The code in this repository is released under the [MIT License](LICENSE).
`install_backend.sh` downloads 2DGS, which has its own non-commercial license
(the Gaussian-Splatting License). MonoMVSNet and the datasets also keep their
own terms.

## Acknowledgments

This work builds on
[2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) and
[3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting),
uses MonoMVSNet for the MVS anchors, and evaluates on DTU, Tanks and Temples and
Mip-NeRF 360.
