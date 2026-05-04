# Codex Goal: Replay Buffer Performance Experiments

This goal prompt is stored in `goal.md` in the repository root. If auto-compaction or context loss happens, reopen `goal.md` first and continue from it rather than reconstructing the task from memory.

## Goal

Modify the off-policy replay buffer path, which currently uses uniform sampling, so agents using `utils.datasets.ReplayBuffer` either increase eval coverage performance, or alternatively improves sample efficiency while maintaining eval coverage (ideally both). Formulate and test hypotheses from the code and empirical results.

## Scope

- Primary files: `utils/datasets.py`, `benchmark/engine.py`, `benchmark/registry.py`, `benchmark/launchers.py`, tests, and experiment scripts as needed.
- Primary agents: `csf`. Exclude all other agents. 
- Primary env for now: `ant` only. Use the custom Ant environment vendored in this repository through `main_benchmark.py`; do not switch to an external Ant implementation.
- Do not run `half_cheetah` or the broader suite until an Ant-only candidate has passed the local tests and the Ant experiment gates below.
- Preserve eval semantics, env wrappers, update ratios, seed handling, and `evaluation/pretraining.num_unique_states`.

## Hard Constraints

- All new branches MUST be named `codex/<short-description>`, where `short-description` is 1-2 words or abbreviations separated by hyphens.
- All new worktrees MUST be named `misl-<short-description>`, using the same `short-description` as the branch name. 
- All new worktrees MUST be located in `/scratch/gpfs/EHAZAN/jl5824`. Example: `/scratch/gpfs/EHAZAN/jl5824/misl-example`. 
- Candidates which improve the desired metrics across seeds `0,1,2` (see below for acceptance criteria) should be brought into branch `codex/main` in the current worktree, `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax`. 
- Hard reject any candidate that takes more than 12 hours wall-clock time, even if sample efficiency or eval coverage performance improves.
- Prefer improvements that reduce or maintain required GPU-hours. Do not accept a replay method that only improves eval coverage or sample efficiency by spending substantially more wall-clock time.

## Measurement

- Primary metric: `evaluation/pretraining.num_unique_states`.
- Canonical CSF baseline: use `results/experiments/ant_halfcheetah_60m_6677654` as the baseline performance reference for CSF comparisons. For the current Ant-only phase, the primary baseline eval file is `results/experiments/ant_halfcheetah_60m_6677654/runs/ant/csf/seed_0/eval.csv`.
- Step count: 60 million, as in the baseline run. 
- Sample-efficiency metrics:
  - AUC of eval coverage vs env steps.
  - First eval step reaching 90% and 95% of matched Ant baseline final coverage.
- Wall-clock metrics:
  - SLURM elapsed time from `sacct`.
  - `time/total_time`, `time/epoch_time`, and throughput metrics from `train.csv`.
- Acceptance gate:
  - Final Ant coverage mean must be at least 95% of matched Ant baseline final coverage.
  - No severe CSF regression on Ant.
  - Accept as a final-coverage improvement if end-of-training `evaluation/pretraining.num_unique_states` increases by at least 10%, while satisfying the wall-clock hard constraint.
  - Accept as a sample-efficiency improvement if the candidate reaches 95% of matched Ant baseline final coverage in roughly 15% fewer environment steps, i.e. at or before 85% of the baseline step count required to reach that same threshold, while final Ant coverage remains at least 95% of baseline and the wall-clock hard constraint is satisfied.
  - Confirm promising results with seeds `0,1,2`. (Start with seed `0` only.) 

## Workflow

1. Read context first: `README.md`, `main_benchmark.py`, `benchmark/engine.py`, `benchmark/registry.py`, `benchmark/launchers.py`, `utils/datasets.py`, `utils/evaluation.py`, `utils/pretraining_metrics.py`, `agents/csf.py`, `agents/metra.py`, tests, and existing `results/experiments/`.
2. Establish a fresh baseline if previous results are not directly comparable to the current code.
3. Spawn subagents to keep main context clean:
   - High-effort explorer: map replay-buffer interfaces, test coverage, and result-analysis needs.
   - High-effort worker(s): implement independent replay-buffer hypotheses in separate `codex/<description>` branches or worktrees.
   - Medium-effort verifier: aggregate CSVs, inspect SLURM/wandb outputs, compare against gates, and flag wall-clock regressions.
   - Any subagent that submits a SLURM job must monitor it periodically after it starts successfully: every 15 minutes during the first hour of runtime, then every 30 minutes thereafter until completion, timeout, or failure. Monitoring means checking for training collapse, runtime errors, failed evals, NaNs, missing/stale CSV updates, and abnormal wall-clock slowdowns; if any of these happen, the subagent must debug the failure rather than only reporting scheduler status.
4. Keep one hypothesis per branch/worktree. Do not mix unrelated ideas.
5. Add focused unit tests for sampling correctness, edge cases, determinism where applicable, and compatibility with `return_next_actions`.
6. Run:
   - `uv run python -m unittest discover -s tests`
   - The benchmark smoke test from `AGENTS.md`, with an explicit results directory under `results/test_runs/`, for example:
     `uv run python main_benchmark.py --agents=csf,metra --envs=ant,half_cheetah --seeds=0,1 --train_steps=2 --seed_steps=1 --eval_interval=1 --eval_episodes=1 --save_dir=results/test_runs/smoke_<short-description>`
   - SLURM experiments only after local tests pass.

## Experiment Logging

- Maintain `experiments.md` in repo root.
- Each entry format: `YYYY-MM-DD name: 1-2 sentence summary. See experiments/YYYY-MM-DD_short-description.md`.
- Each detailed file must include:
  - Hypothesis
  - Branch/worktree
  - Code changes
  - Exact commands
  - SLURM job IDs
  - `results/experiments/...` directories
  - `results/slurm_logs/...` files
  - Wandb offline directories and sync status
  - Metric table
  - Wall-clock comparison against baseline
  - Decision

## SLURM

- Prefer batch array jobs, one GPU per `(agent, seed)` for the Ant-only phase.
- Use account `eladgroup`, partition `pli`, QOS `pli-low`, and GPU constraint `gpu80`.
- Write a dedicated submission script for this experiment rather than relying on the generic `main_benchmark.py --launcher=slurm` path. The script must encode the required account, partition, QOS, GPU constraint, job name, result directory, wandb offline settings, exact Ant-only CSF run matrix, and SLURM mail settings `#SBATCH --mail-type=BEGIN,END,FAIL` plus `#SBATCH --mail-user=jl5824@princeton.edu`.
- Use descriptive SLURM job names that identify the project, Ant-only scope, replay hypothesis, agent set, and run length when possible, for example `csf-ant-replay-<hypothesis>-4h`.
- Minimize requested GPU time per job. Start with the smallest request supported by previous comparable runs.
- Do not request more than 12 hours.
- Validated preflight forms:
  - `sbatch --test-only --account=eladgroup --partition=pli --qos=pli-low --gres=gpu:1 --constraint=gpu80 --cpus-per-task=8 --time=04:00:00 --wrap='hostname'`
  - `sbatch --test-only --account=eladgroup --partition=pli --qos=pli-low --gres=gpu:1 --constraint=gpu80 --cpus-per-task=8 --time=06:00:00 --wrap='hostname'`
  - `sbatch --test-only --account=eladgroup --partition=pli --qos=pli-low --gres=gpu:1 --constraint=gpu80 --cpus-per-task=8 --time=12:00:00 --wrap='hostname'`
- Always run `sbatch --test-only ...` before submission.
- After submission, record the job ID immediately in the detailed experiment note, wait until the job has started successfully, then monitor with `squeue`, `sacct`, run logs, and partial `train.csv`/`eval.csv` outputs using the cadence above.
- Autonomous loop: when Codex is only waiting on cluster output, it should first write all run state to `experiments.md`, detailed experiment notes, and monitor JSONs. It may then run `scripts/resume_codex_on_state_change.sh --detach --poll-seconds 900 --session-id <codex-session-id> --job-id <slurm-job-id> --resume-on-completion <run-log-or-artifact>...` and end its turn. The watcher itself has no reasoning context; it relies on `codex exec resume <session-id>` for conversation history and on repo artifacts for source-of-truth state. Its `/goal resume` prompt must tell Codex to read `goal.md`, `experiments.md`, latest `experiments/` notes, and watcher/monitor state before acting, and to avoid repeating completed work; on job completion, it should briefly identify the terminal job state and ask Codex to inspect outputs, update notes, and run the needed wall-clock/metric checks.
- Do not modify `goal.md` unless absolutely necessary. Any modifications must be as **concise** as possible. 
- Avoid long interactive allocations; use them only for short CUDA/JAX diagnosis.
- Cluster jobs must pass `--wandb --wandb_mode=offline` to benchmark runs or set the equivalent `RunConfig` fields in dedicated scripts. Do not rely only on the `WANDB_MODE` environment variable unless the script explicitly propagates it into `RunConfig.wandb_mode`.

## Wandb

- Use entity `joshua-lin` and project `misl-in-jax`.
- Generate runs offline on the GPU cluster.
- For `main_benchmark.py` invocations, pass `--wandb --wandb_entity=joshua-lin --wandb_project=misl-in-jax --wandb_mode=offline`.
- After jobs complete, sync from a networked login node, for example:
  - `find results/experiments/<exp>/runs -path '*/wandb/offline-run-*' -type d -print0 | xargs -0 -n1 uv run wandb sync`
- All graphs should be generated through wandb after sync.
- The detailed experiment note must record synced wandb run/group links.
