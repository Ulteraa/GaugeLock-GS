# Run records

One folder per Tanks and Temples or Mip-NeRF 360 run from the paper's
supplement. Each folder holds:

- `README.md`: the run's design, written when the run was set up
- `protocol.py` and `PROTOCOL_LOCK.json`: the frozen protocol
- `PREPARATION.json`, `ANCHOR_RESULT.json` and `VIEW_MAP.json`: data and anchor
  preparation
- `RUN_RESULT.json`: final status, checks and metrics
- RGB metrics at 80K and 100K steps (`ALL<n>_TRAINING_RECONSTRUCTION*.json` on
  the fitted views for Tanks and Temples, `HELDOUT_RGB_TRANSDUCTIVE*.json` on
  held-out views for Mip-NeRF 360), plus contact metrics
- `training.jsonl`: the training log

Checkpoints, PLY files and rendered images are not included.

| Dataset | Runs | Status |
| --- | --- | --- |
| Mip-NeRF 360 | bicycle, bonsai, counter, flowers, garden, room, stump, treehill | All passed. Kitchen has no completed run. |
| Tanks and Temples | Barn, Ignatius, Meetingroom, Truck | All passed. |
| Tanks and Temples | Courthouse | Failed the `densification_executed` check. Kept as a failure diagnostic and excluded from the paper's averages. Caterpillar has no completed run. |

The install and run commands inside each run's README refer to the per-run
package that the run was made with, which is not part of this repository. To
run a scene with this repository, use `code/run.py`; see
[code/README.md](../code/README.md).
