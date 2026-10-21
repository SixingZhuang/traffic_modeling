# Documentation For Usage & Operations
This document should map out current state of the codebase, guidelines for usage, and pointers on how to reproduce core functionalities. A human or agent should be able to read this document and cleanly be able to set up everything including data preprocessing, training, evaluation, ablation studies, and visualization. This document should be regularly pruned to ensure it gives recommendations that describe the code as it exists now rather than as it once did.

Below the line:
- **Harness gaps**, first and brief: what is referenced but not yet implemented, so a fresh clone knows what will fail. Delete rows as they are filled, then the section.
- **Environment**: conda env, every env var the configs read and what breaks without it, marker files the entrypoint requires, where datasets live on this cluster.
- **Quickstart** in increasing cost: a CPU smoke test that exercises the full path, single GPU, multi GPU. Copy-pasteable as written.
- **Config composition**: the entrypoint config, the data contract it enforces, package syntax for wiring datamodules into train/val/test, group vs leaf overrides, and any ordering that leaks into behaviour.
- **Data**: one row per datamodule — expected input layout, what it is for, which is the default. Then the preprocessing to reach that layout, and per-module behaviour that silently changes what the model sees (filters, dedup, resampling, how a streaming epoch is defined).
- **SLURM**: partitions and which to prefer, the allocation to charge, a working sbatch script, and the launcher/config invariants that must agree.
- **Outputs**: run directory layout, what lands where, how loggers are selected.
- **Evaluation**: how to reproduce a reported number, and how the reported protocol differs from any cheaper in-training proxy. Conflating the two makes SOTA.md meaningless.
- **Sweeps and visualization**: multirun usage, one experiment config per claim, and how tables and figures are produced (provtab for LaTeX).
- **Gotchas**: the sharp edges that cost an hour — defaults that are not what you want, values that must be set per experiment, prompts that hang batch jobs, anything pinned at import time.
- **Where things go**: the directory map, so new code and scratch work land correctly without asking.

Maintenance:
- Update in the same turn as the change that invalidated it; a wrong instruction here gets followed.
- Document only what has actually been run. Mark untested commands as untested, or leave them out.
- Cite `path:line` for claims about behaviour, and re-verify pointers when the target file changes.
- Write down every path a result depends on — `agent/`, `logs/`, `audit/`, `*.json`, `*.parquet`, `*.ckpt` are gitignored.
- Delete stale instructions rather than annotating them. Exception: a retired procedure that produced an artifact still in use goes to `agent_legacy/usage/` with a note on what replaced it.
- Keep it readable start to finish. A section outgrowing that should push detail into a docstring or a runnable `scripts/` example, leaving a pointer here.

##### MODIFY UNDER THIS LINE #####

## Reproducing the image-driven baseline (eval only, released weights)

Reproduces Workman & Hadzic (ECCV 2024) Micro speed metrics on DTS++ NYC test. **No retraining** — uses the released checkpoint. See `SOTA.md` for the numbers and metric contract.

**Cluster (EIT / WashU SEAS, SLURM):** `ssh.engr.wustl.edu` is a thin login gateway "not for CPU/RAM/disk-heavy tasks" — build envs and run jobs via SLURM, not on it. Lab partition `condo-jacobsn` (node `osprey`, 3× A40) is usually full → prefer `general-gpu`. Account: `engr-lab-jacobsn`. Compute nodes have internet (downloads work inside jobs). Home is ~10 GB → conda + data live on `/project/osprey/scratch/<ldap>` (symlinked into home); repo lives there too.

**1. Environment** (build inside a SLURM job, not on the login node):
```
conda env create -f baselines/image-driven/resources/environment.yml
conda activate image-driven
pip install "setuptools<81"      # Lightning 2.2.1 imports pkg_resources, removed in setuptools>=81
```

**2. Data + weights** — download to the gitignored `data/`, then symlink into the baseline:
```
# gdown ids: model.zip 1-SheCk6_ndW_I2NBN0v-06HgIFESEPN3 ; DTS++ sparse 1s99G8MQyN6jg6tRYX8v3sezLeZmNTXtn
# (DTS++ dense 1MeGitCbeMYqFlkQG9mEL7gJ88ICM3sf2 — future work only)
# unzip dts++.zip and model.zip inside data/, then:
ln -s <repo>/data                              baselines/image-driven/dts++
mkdir -p                                       baselines/image-driven/logs
ln -s <repo>/data/geo_mlp_student_multitask    baselines/image-driven/logs/geo_mlp_student_multitask
```
DTS++ sparse reproduces the reported numbers; the dense variant is for follow-on work (`--dense=True`).

**3. Run eval** (needs a GPU — sbatch on `general-gpu`, script `eval.sh`):
```
cd baselines/image-driven/eval
python compute_speed_metrics.py           # defaults reproduce the paper's "Ours" (Micro)
```
Result → `audit/repro_eval_new_york.log`; expect RMSE 8.84 / MAE 6.64 / R² 0.63.

**Gotchas (cost an hour each):** login node is a gateway, build/run via SLURM; `setuptools<81`; `osprey` usually full → `general-gpu`; DTS++ sparse (not dense) for the reported numbers; `ln -s` never creates its target dir, and it nests inside an existing dir (e.g. a pre-existing `~/.cache` from VS Code) instead of replacing it.

**Where things go:** big blobs → `data/` (gitignored); vendored baseline → `baselines/image-driven/` (gitignored); run logs / eval output → `audit/`; SLURM job scripts (`download_data.sh`, `eval.sh`) → `scripts/` (gitignored).
