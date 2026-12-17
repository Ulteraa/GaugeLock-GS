from __future__ import annotations

from pathlib import Path


SCENE = "Meetingroom"
VIEW_COUNT = 371
FIT_IDS = list(range(VIEW_COUNT))
RECONSTRUCTION_IDS = FIT_IDS.copy()
CONTACT_IDS = [0, 74, 148, 222, 296, 370]

PYTHON = Path("/workspace/venvs/gaugelock-gs/bin/python")
SOURCE_ROOT = Path("/workspace/gaugelock_gs_scan24")
MONOMVS_SOURCE = Path("/workspace/external/MonoMVSNet")
MONOMVS_DERIVED = Path("/workspace/external/MonoMVSNet_gaugelock_tnt_meetingroom_v1")
MONOMVS_COMMIT = "04858189f0f69b9299750a7c5d2fd168c64086e7"
MONOMVS_CHECKPOINT = MONOMVS_SOURCE / "checkpoints/bld_ft/bld_best.ckpt"

SOURCE_SCENE = Path(
    "/workspace/data/TanksAndTemples/TNT_GOF/TrainingSet/Meetingroom"
)
SOURCE_COLMAP = SOURCE_SCENE / "sparse/0"
PREPARED_ROOT = Path(
    "/workspace/data/TanksAndTemples/gaugelock_tnt_meetingroom_v1"
)
PREPARED_SCENE = PREPARED_ROOT / "intermediate/Meetingroom"
MONOMVS_OUTPUT = Path("/workspace/gaugelock_tnt_meetingroom_v1/monomvs_all371")
MONOMVS_PLY = MONOMVS_OUTPUT / "Meetingroom.ply"

EXPERIMENT_ROOT = Path("/workspace/gaugelock_tnt_meetingroom_nobirth_100k_v1")
ANCHOR_ROOT = EXPERIMENT_ROOT / "anchors/Meetingroom"
FOREGROUND_ANCHORS = ANCHOR_ROOT / "anchors_frozen.npz"
BACKGROUND_SEEDS = ANCHOR_ROOT / "background_free_seeds.npz"
ANCHOR_LOCK = ANCHOR_ROOT / "PROTOCOL_LOCK.json"
ANCHOR_RESULT = ANCHOR_ROOT / "ANCHOR_RESULT.json"
CACHE_ROOT = EXPERIMENT_ROOT / "cache/Meetingroom"
RUN_OUTPUT = EXPERIMENT_ROOT / "runs/Meetingroom/nobirth_all371_100k"

SEED = 1
MAX_RGB_LONG_EDGE = 1600
SH_DEGREE = 3
TRAINING_STEPS = 100_000
MILESTONE_STEPS = [5_000, 10_000, 20_000, 40_000, 60_000, 80_000, 100_000]
CHECKPOINT_STEPS = MILESTONE_STEPS.copy()
MATCHED_ALL371_STEP = 80_000
EXPERIMENT_SCHEMA = "gaugelock.tnt_meetingroom.nobirth_multiscene.v1"
CHECKPOINT_SCHEMA = "gaugelock.tnt_meetingroom.nobirth_multiscene.resume.v1"
LATEST_CHECKPOINT = RUN_OUTPUT / "checkpoints/latest.pt"

LAMBDA_DSSIM = 0.2
LAMBDA_SCALE = 1e-5
COLOR_LR = 0.01
OPACITY_LR = 0.01
SCALE_LR = 0.003
ROTATION_LR = 0.002

# Center learning rates are multiplied by the frozen scene extent. The
# dimensionless coefficients reproduce 5e-4 -> 5e-6 for an extent of 2.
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

# Scene-independent initialization. MonoMVS foreground capacity is bounded to
# approximately the same trusted population used by the Train-scene study.
FOREGROUND_TARGET_MIN = 1_800_000
FOREGROUND_TARGET_MAX = 2_200_000
# Scene-independent robust policies. MonoMVS fused clouds can contain a tiny
# number of extreme points; absolute maxima must not define the render-only
# background sphere or the exported trusted geometry.
FOREGROUND_INLIER_QUANTILE = 0.999
SHELL_POINT_RADIUS_QUANTILE = 0.995
SHELL_MAX_RADIUS_TO_SCENE_EXTENT = 30.0
SHELL_LONGITUDE_BINS = 512
SHELL_LATITUDE_BINS = 256
SHELL_PIXEL_STRIDE = 16
SHELL_RADIUS_MULTIPLIER = 3.0
SHELL_MIN_SUPPORT = 2

# Meetingroom is not an official MonoMVSNet benchmark scene. These fixed fusion
# settings are copied from the frozen Train-scene setting and are not tuned
# against Meetingroom ground truth.
MONOMVS_FUSION_SETTINGS = {
    "s": 3,
    "confidence": 0.5,
    "pixel_distance_base": 0.25,
    "relative_depth_difference_base": 1.0 / 1600.0,
    "fusion_views": 11,
}
