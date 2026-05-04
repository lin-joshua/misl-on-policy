# 2026-05-04 Recent Seed-0 Submit

## Hypothesis

The recent-uniform replay mixture may improve CSF Ant sample efficiency while retaining enough uniform sampling to preserve final coverage.

## Branch/worktree

- Branch: `codex/recent`
- Worktree: `/scratch/gpfs/EHAZAN/jl5824/misl-recent`
- Submission guard run from `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax`

## Code changes

- No new candidate-code changes in this entry.
- This entry records the post-update SLURM test-only and real submission after the helper scripts were changed to `eladgroup`/`pli`/`pli-low`.

## Exact commands

```bash
uv run python scripts/check_replay_submission_ready.py /scratch/gpfs/EHAZAN/jl5824/misl-recent/scripts/pretrain_csf_ant_recent.slurm --output_json results/test_runs/replay_submission_ready_recent_post_update.json
uv run python scripts/check_replay_slurm_script.py /scratch/gpfs/EHAZAN/jl5824/misl-recent/scripts/pretrain_csf_ant_recent.slurm --output_json results/test_runs/replay_candidate_script_check_recent_post_update.json
uv run python scripts/submit_replay_candidate.py /scratch/gpfs/EHAZAN/jl5824/misl-recent/scripts/pretrain_csf_ant_recent.slurm --output_json results/test_runs/replay_submit_guard_recent_post_update_test_only.json
uv run python scripts/submit_replay_candidate.py /scratch/gpfs/EHAZAN/jl5824/misl-recent/scripts/pretrain_csf_ant_recent.slurm --submit --output_json results/test_runs/replay_submit_guard_recent_post_update_submit.json
squeue -j 7658406 -o '%.18i %.9P %.40j %.8u %.2t %.10M %.10l %.20S %.30R'
sacct -j 7658406 --format=JobID,JobName%40,Partition,Account,QOS,State,ExitCode,Elapsed,Timelimit,Start,End -P
scontrol show job 7658406
squeue --start -j 7658406
uv run python scripts/monitor_ant_csf_replay.py --run_dir /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0 --job_id 7658406 --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.out --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.err --output_json results/test_runs/replay_recent_7658406_monitor_initial.json
date '+%Y-%m-%dT%H:%M:%S %Z'
squeue -j 7658406 -o '%.18i %.9P %.40j %.8u %.2t %.10M %.10l %.20S %.30R'
sacct -j 7658406 --format=JobID,JobName%40,Partition,Account,QOS,State,ExitCode,Elapsed,Timelimit,Start,End -P
squeue --start -j 7658406
uv run python scripts/monitor_ant_csf_replay.py --run_dir /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0 --job_id 7658406 --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.out --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.err --output_json results/test_runs/replay_recent_7658406_monitor_pending_20260504T010341.json
uv run python scripts/report_replay_goal_status.py --output_json results/test_runs/replay_goal_status_after_recent_submit.json || true
date '+%Y-%m-%dT%H:%M:%S %Z'
squeue -j 7658406 -o '%.18i %.9P %.40j %.8u %.2t %.10M %.10l %.20S %.30R'
sacct -j 7658406 --format=JobID,JobName%40,Partition,Account,QOS,State,ExitCode,Elapsed,Timelimit,Start,End -P
squeue --start -j 7658406
uv run python scripts/monitor_ant_csf_replay.py --run_dir /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0 --job_id 7658406 --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.out --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.err --output_json results/test_runs/replay_recent_7658406_monitor_pending_20260504T010530.json
date '+%Y-%m-%dT%H:%M:%S %Z'
squeue -j 7658406 -o '%.18i %.9P %.40j %.8u %.2t %.10M %.10l %.20S %.30R'
sacct -j 7658406 --format=JobID,JobName%40,Partition,Account,QOS,State,ExitCode,Elapsed,Timelimit,Start,End -P
squeue --start -j 7658406
uv run python scripts/monitor_ant_csf_replay.py --run_dir /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0 --job_id 7658406 --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.out --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.err --output_json results/test_runs/replay_recent_7658406_monitor_pending_20260504T010702.json
date '+%Y-%m-%dT%H:%M:%S %Z'
squeue -j 7658406 -o '%.18i %.9P %.40j %.8u %.2t %.10M %.10l %.20S %.30R'
sacct -j 7658406 --format=JobID,JobName%40,Partition,Account,QOS,State,ExitCode,Elapsed,Timelimit,Start,End -P
squeue --start -j 7658406
uv run python scripts/monitor_ant_csf_replay.py --run_dir /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0 --job_id 7658406 --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.out --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.err --output_json results/test_runs/replay_recent_7658406_monitor_pending_20260504T010857.json
```

## SLURM job IDs

- `7658401`: guarded post-update test-only pseudo job; returned `0`.
- `7658405`: test-only pseudo job inside guarded real submission; returned `0`.
- `7658406`: real seed-0 Ant-only CSF recent replay array job. Initial state was `PENDING`; scheduler evidence showed `Account=eladgroup`, `Partition=pli`, `QOS=pli-low`, `Features=gpu80`, `TresPerNode=gres/gpu:1`, and `TimeLimit=12:00:00`. `squeue --start` estimated start `2026-05-05T07:30:00` on `della-k18g3`. Rechecked at `2026-05-04T01:03:41 EDT`; state remained `PENDING`, reason `Priority`, with the same start estimate. Rechecked at `2026-05-04T01:05:30 EDT`; state remained `PENDING`, reason `Priority`, with estimated start `2026-05-05T03:18:00` on `della-k13g3`. Rechecked at `2026-05-04T01:07:02 EDT`; state remained `PENDING`, reason `Priority`, with estimated start `2026-05-05T00:18:00` on `della-k18g2`. Rechecked at `2026-05-04T01:08:57 EDT`; state remained `PENDING`, reason `Priority`, with estimated start `2026-05-05T06:24:00` on `della-k16g1`.

## Results directories

- Candidate results: `/scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406`
- Guard outputs in main worktree:
  - `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/test_runs/replay_submission_ready_recent_post_update.json`
  - `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/test_runs/replay_candidate_script_check_recent_post_update.json`
  - `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/test_runs/replay_submit_guard_recent_post_update_test_only.json`
  - `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/test_runs/replay_submit_guard_recent_post_update_submit.json`
  - `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/test_runs/replay_recent_7658406_monitor_initial.json`
  - `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/test_runs/replay_recent_7658406_monitor_pending_20260504T010341.json`
  - `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/test_runs/replay_recent_7658406_monitor_pending_20260504T010530.json`
  - `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/test_runs/replay_recent_7658406_monitor_pending_20260504T010702.json`
  - `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/test_runs/replay_recent_7658406_monitor_pending_20260504T010857.json`
  - `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/test_runs/replay_goal_status_after_recent_submit.json`

## SLURM logs

- Actual stdout path: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.out`
- Actual stderr path: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.err`
- Relative `#SBATCH --output/--error` paths resolved against the submission workdir, not this candidate worktree.

## Wandb offline directories and sync status

- Expected offline directory after start: `/scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0/wandb/offline-run-*`
- Sync status: pending job completion.

## Metric table

| Run | Seed(s) | Step | `evaluation/pretraining.num_unique_states` | AUC | 90% step | 95% step | Wall clock |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline `ant_halfcheetah_60m_6677654` CSF Ant | 0 | 60,000,000 | 2856.0 | 139,997,800,000 | 19,100,000 | 26,900,000 | 06:53:59 SLURM elapsed |
| Recent candidate `7658406` | 0 | Pending | Pending | Pending | Pending | Pending | Pending |

## Wall-clock comparison against baseline

Pending candidate completion. The job is capped at `12:00:00`; after completion, run the wall-clock checker from the main worktree and record the result.

## Decision

Submitted and pending. Monitor outputs are expectedly missing CSVs/logs because the job has not started. `report_replay_goal_status.py` now marks readiness done but `compliant_60m_candidate_seed0`, wall-clock evidence, wandb links, and seed `0,1,2` gates missing or blocked. Continue monitoring with `squeue`, `sacct`, logs, and partial CSVs after the job starts; acceptance remains pending.
