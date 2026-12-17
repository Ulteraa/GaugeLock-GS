from __future__ import annotations

from pathlib import Path


SCENE = "counter"
VIEW_COUNT = 240
ALL_IDS = list(range(VIEW_COUNT))
HELDOUT_IDS = [index for index in ALL_IDS if index % 8 == 0]
FIT_IDS = [index for index in ALL_IDS if index % 8 != 0]
RECONSTRUCTION_IDS = HELDOUT_IDS.copy()
CONTACT_IDS = [0, 48, 96, 136, 184, 232]
HELDOUT_NVS_CLAIM = False
TRANSDUCTIVE_GEOMETRY = True

PYTHON = Path("/workspace/venvs/gaugelock-gs/bin/python")
SOURCE_ROOT = Path("/workspace/gaugelock_gs_scan24")

HF_DATASET_REPO = "nvs-bench/mipnerf360"
HF_DATASET_REVISION = "2e0758f7f5d2bf82d5a29c795d3cbfb64af35474"
DOWNLOAD_ROOT = Path("/workspace/data/mipnerf360_hf")
SOURCE_SCENE = DOWNLOAD_ROOT / SCENE
SOURCE_COLMAP = SOURCE_SCENE / "sparse/0"
# nvs-bench/mipnerf360 stores its already-downsampled benchmark RGB under
# ``images``.  For Counter these are the indoor benchmark-resolution inputs;
# they correspond to the conventional 2x indoor evaluation scale and must not
# be downsampled a second time.
SOURCE_IMAGES = SOURCE_SCENE / "images"
GEOMETRY_ROOT = Path("/workspace/data/mipnerf360_dense_colmap_fullscene_v4") / SCENE
SCALED_SPARSE_MODEL = GEOMETRY_ROOT / "sparse_benchmark_images"
DENSE_WORKSPACE = GEOMETRY_ROOT / "dense"
DENSE_FUSED_PLY = DENSE_WORKSPACE / "fused.ply"
GEOMETRY_PROVENANCE = GEOMETRY_ROOT / "GEOMETRY_PROVENANCE.json"

EXPERIMENT_ROOT = Path(
    "/workspace/gaugelock_mipnerf360_counter_densecolmap_nobirth_100k_v4_2"
)
PREPARED_SCENE = EXPERIMENT_ROOT / "prepared/counter"
ANCHOR_ROOT = EXPERIMENT_ROOT / "anchors/counter"
FOREGROUND_ANCHORS = ANCHOR_ROOT / "anchors_frozen.npz"
BACKGROUND_SEEDS = ANCHOR_ROOT / "background_free_seeds.npz"
ANCHOR_LOCK = ANCHOR_ROOT / "PROTOCOL_LOCK.json"
ANCHOR_RESULT = ANCHOR_ROOT / "ANCHOR_RESULT.json"
CACHE_ROOT = EXPERIMENT_ROOT / "cache/counter"
RUN_OUTPUT = EXPERIMENT_ROOT / "runs/counter/nobirth_train210_test30_100k"

SEED = 1
MAX_RGB_LONG_EDGE = 1600
SH_DEGREE = 3
TRAINING_STEPS = 100_000
MILESTONE_STEPS = [5_000, 10_000, 20_000, 40_000, 60_000, 80_000, 100_000]
CHECKPOINT_STEPS = MILESTONE_STEPS.copy()
MATCHED_HELDOUT_STEP = 80_000
EXPERIMENT_SCHEMA = "gaugelock.mipnerf360.counter.densecolmap_fullscene.nobirth_transductive.v4"
CHECKPOINT_SCHEMA = "gaugelock.mipnerf360.counter.densecolmap_fullscene.nobirth_transductive.resume.v4"
LATEST_CHECKPOINT = RUN_OUTPUT / "checkpoints/latest.pt"

LAMBDA_DSSIM = 0.2
LAMBDA_SCALE = 1e-5
COLOR_LR = 0.01
OPACITY_LR = 0.01
SCALE_LR = 0.003
ROTATION_LR = 0.002
FREE_CENTER_LR_INITIAL_RELATIVE = 2.5e-4
FREE_CENTER_LR_FINAL_RELATIVE = 2.5e-6

INITIAL_RESIDUAL_SEED_ENABLED = False
ONLINE_RESIDUAL_BIRTHS_ENABLED = False
DENSIFY_FROM_STEP = 500
DENSIFY_UNTIL_STEP = 50_000
DENSIFY_INTERVAL = 250
DENSIFY_GRAD_QUANTILE = 0.90
DENSIFY_GRAD_FLOOR = 1e-7
DENSIFY_MAX_NEW_PER_EVENT = 50_000
FREE_MAX_PRIMITIVES = 2_500_000
TOPOLOGY_EXECUTION_GATE_STEP = 5_000
PRUNE_FROM_STEP = 1_000
PRUNE_OPACITY_THRESHOLD = 0.005
PERCENT_DENSE = 0.01
PRUNE_GRACE_STEPS = 500

FOREGROUND_TARGET_MIN = 1_000_000
FOREGROUND_TARGET_MAX = 2_200_000
DENSE_FUSED_MIN_VERTICES = 1_000_000
FOREGROUND_INLIER_QUANTILE = 0.999
SHELL_POINT_RADIUS_QUANTILE = 0.995
SHELL_MAX_RADIUS_TO_SCENE_EXTENT = 30.0
SHELL_LONGITUDE_BINS = 512
SHELL_LATITUDE_BINS = 256
SHELL_PIXEL_STRIDE = 16
SHELL_RADIUS_MULTIPLIER = 3.0
SHELL_MIN_SUPPORT = 2

# Trusted geometry is reconstructed as COLMAP dense/fused.ply from the official
# full-scene cameras/images. Held-out RGB is excluded from GaugeLock fitting,
# but the geometry is transductive and no strict held-out NVS claim is made.
