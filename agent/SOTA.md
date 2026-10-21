# State of the Art Board
The best five designs this project has produced, ranked, with the baseline numbers that give them context. The one place to answer "what is our best result, and is it actually better than what existed". A leaderboard, not a notebook: work in progress lives in ACTIVE.md, evicted designs in `agent_legacy/sota/`.

Below the line:
- **Metric contract**, written before any number is admitted: exact definition, eval split and size, protocol (for retrieval, single- vs multi-caption ground truth, gallery size, query direction), the code path that computes it, and which direction is better. Numbers from different contracts never share a table.
- **Baselines**, split into author-reported and reproduced-here — the gap between the two is itself a finding. Reproduced ones need full provenance and a pointer into `baselines/`. Baselines are context and are never evicted to make room for a design.
- **At most five ranked entries**: rank, short name, the one-line design idea, primary metric, and deltas against the relevant baseline and the previous best.
- **Provenance per entry**, non-negotiable: commit SHA, launch command or experiment config, run dir, wandb id, seed(s), eval script, hardware and wall-clock, date. An entry that cannot be re-run from its own row does not belong — `agent/` and every artifact type are gitignored, so the row is the record.
- **Variance** where known: seeds run, spread, and whether the top gap exceeds it. Say so explicitly when a ranking sits inside the noise floor.
- **Eviction log**: what was displaced, by what, when, and where its detail went.

Maintenance:
- Update in the turn a run clears the current fifth place. An unrecorded winning run is a lost result.
- Admission is gated on the checklist, not enthusiasm: the contract must already cover the number, provenance must be complete, and the eval must have used the reported protocol rather than the cheaper in-training proxy. Otherwise it stays in ACTIVE.md.
- A sixth qualifier displaces the weakest: write it to `agent_legacy/sota/YYYY-MM-DD_<slug>.md` with provenance and what superseded it, then log the eviction. The board never exceeds five.
- If the metric contract changes, every number on the board is invalid. Archive the whole board under the old contract, state the new one, and rebuild. Never mix.
- Paper tables are collated from these rows with provtab, so keep them clean enough to be the source.

##### MODIFY UNDER THIS LINE #####

## Metric contract — image-driven dynamic-speed reproduction

- **Metrics**: RMSE, MAE (km/h) and R² over directed road segments. Lower RMSE/MAE better; higher R² better.
- **Split**: DTS++ (sparse) **New York test** split — `baselines/image-driven/dts++/test_new_york.txt`, with fixed `(dow, hour)` per tile.
- **Protocol**: predicted per-pixel speed and observed speed are mean-pooled per directed segment (`nets/ops.aggregate`), then MSE/MAE/R² over all segments; R² baseline = train-set mean speed (18.93 mph → km/h). This matches the paper's **"Micro"** table. Sparse aggregation (`--dense=False`, default).
- **Code path**: `baselines/image-driven/eval/compute_speed_metrics.py`, defaults `method=multitask loss=student decoder=mlp city=new_york`.
- Numbers from a different contract (Cincinnati, `--dense`, macro) never share this table.

## Baselines

**Author-reported** (Workman & Hadzic, ECCV 2024, "Ours", Micro):

| RMSE | MAE | R² |
|---|---|---|
| 8.84 | 6.64 | 0.63 |

Source: paper results / `traffic-model-extension-plan.pdf` §3.

**Reproduced here** (matches author-reported to reported precision — exact values in the run log):

| RMSE | MAE | R² |
|---|---|---|
| ≈8.84 | ≈6.64 | ≈0.63 |

Provenance:
- **Checkpoint**: released `model.zip` → `logs/geo_mlp_student_multitask/lightning_logs/version_0/checkpoints/epoch=40-step=25800.ckpt`
- **Eval**: `baselines/image-driven/eval/compute_speed_metrics.py` (defaults), sbatch `eval.sh`
- **Data**: DTS++ sparse (gdown `1s99G8MQyN6jg6tRYX8v3sezLeZmNTXtn`), staged in `data/`, symlinked `baselines/image-driven/dts++ -> data`
- **Env**: conda `image-driven` from `baselines/image-driven/resources/environment.yml` + `pip install "setuptools<81"` (Lightning 2.2.1 imports removed `pkg_resources`)
- **Hardware**: 1× NVIDIA A40, SLURM partition `general-gpu`, account `engr-lab-jacobsn`
- **Run log**: `audit/repro_eval_new_york.log`
- **image-driven commit**: `<fill in: git -C baselines/image-driven rev-parse HEAD>`
- **Date**: 2026-09-25
