# 2026-05-04 Recent Seed-0 Submit

## Hypothesis

The `codex/recent` candidate may improve CSF Ant sample efficiency by mixing uniform replay with a small recent-transition slice while preserving long-horizon coverage diversity.

## Branch/worktree

- Main branch/worktree: `codex/main` at `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax`
- Candidate branch/worktree: `codex/recent` at `/scratch/gpfs/EHAZAN/jl5824/misl-recent`

## Code changes

- Candidate implementation is in `/scratch/gpfs/EHAZAN/jl5824/misl-recent`; see `/scratch/gpfs/EHAZAN/jl5824/misl-recent/experiments/2026-05-03_recent.md`.
- Main-worktree guardrails from the PLI-low helper update were used for readiness, test-only submission, and real submission.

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
date '+%Y-%m-%dT%H:%M:%S %Z'
squeue -j 7658406 -o '%i|%T|%M|%L|%D|%R|%j'
squeue --start -j 7658406
sacct -j 7658406 --format=JobID,JobName%40,Partition,Account,QOS,State,ExitCode,Elapsed,Timelimit,Start,End,AllocTRES,ReqTRES,NodeList -P
uv run python scripts/monitor_ant_csf_replay.py --run_dir /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0 --job_id 7658406 --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.out --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.err --output_json results/test_runs/replay_recent_7658406_monitor_pending_20260504T020008.json
scripts/resume_codex_on_state_change.sh --detach --poll-seconds 900 --min-interval-seconds 900 --metadata-only --session-id 019df190-c7d5-7d22-b301-a9100d9e88d1 --message 'Job 7658406 is the Ant-only CSF recent replay seed-0 run. Check scheduler status, monitor artifacts, update experiment notes, and run acceptance gates if train/eval outputs exist.' /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.out /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.err /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0/train.csv /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0/eval.csv
setsid -f bash -lc "cd /scratch/gpfs/EHAZAN/jl5824/misl-in-jax && env CODEX_WATCHER_DETACHED=1 scripts/resume_codex_on_state_change.sh --detach --poll-seconds 900 --min-interval-seconds 900 --metadata-only --session-id 019df190-c7d5-7d22-b301-a9100d9e88d1 --message 'Job 7658406 is the Ant-only CSF recent replay seed-0 run. Check scheduler status, monitor artifacts, update experiment notes, and run acceptance gates if train/eval outputs exist.' /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.out /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.err /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0/train.csv /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0/eval.csv > results/test_runs/codex_resume_watch/setsid.20260504T0206.log 2>&1 < /dev/null"
tail -80 results/test_runs/codex_resume_watch/setsid.20260504T0206.log
ps -u jl5824 -o pid,ppid,sid,stat,etime,cmd | rg 'resume_codex_on_state_change|sleep 900|setsid.20260504T0206' || true
date '+%Y-%m-%dT%H:%M:%S %Z'
squeue -j 7658406 -o '%i|%T|%M|%L|%D|%R|%j'
squeue --start -j 7658406
sacct -j 7658406 --format=JobID,JobName%40,Partition,Account,QOS,State,ExitCode,Elapsed,Timelimit,Start,End,AllocTRES,ReqTRES,NodeList -P
uv run python scripts/monitor_ant_csf_replay.py --run_dir /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0 --job_id 7658406 --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.out --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.err --output_json results/test_runs/replay_recent_7658406_monitor_pending_20260504T020451.json
tail -80 results/test_runs/codex_resume_watch/setsid.20260504T0206.log
ps -u jl5824 -o pid,ppid,sid,stat,etime,cmd | rg 'resume_codex_on_state_change|sleep 900|setsid.20260504T0206' || true
date '+%Y-%m-%dT%H:%M:%S %Z'
squeue -j 7658406 -o '%i|%T|%M|%L|%D|%R|%j'
sacct -j 7658406 --format=JobID,JobName%40,Partition,Account,QOS,State,ExitCode,Elapsed,Timelimit,Start,End,AllocTRES,ReqTRES,NodeList -P
squeue --start -j 7658406
uv run python scripts/monitor_ant_csf_replay.py --run_dir /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0 --job_id 7658406 --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.out --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.err --output_json results/test_runs/replay_recent_7658406_monitor_pending_20260504T021126.json
scripts/resume_codex_on_state_change.sh --detach --poll-seconds 900 --min-interval-seconds 900 --metadata-only --session-id 019df19b-d9ff-7721-aad6-b21eb4df99e9 --job-id 7658406 --resume-on-completion --message 'Job 7658406 is the Ant-only CSF recent replay seed-0 run. Inspect scheduler status, artifacts, logs, metrics, wall-clock evidence, and update experiment notes; run acceptance gates only if train/eval outputs exist.' --watch-file /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.out --watch-file /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.err --watch-file /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0/train.csv --watch-file /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0/eval.csv
setsid -f bash -lc "cd /scratch/gpfs/EHAZAN/jl5824/misl-in-jax && env CODEX_WATCHER_DETACHED=1 scripts/resume_codex_on_state_change.sh --detach --poll-seconds 900 --min-interval-seconds 900 --metadata-only --session-id 019df19b-d9ff-7721-aad6-b21eb4df99e9 --job-id 7658406 --resume-on-completion --message 'Job 7658406 is the Ant-only CSF recent replay seed-0 run. Inspect scheduler status, artifacts, logs, metrics, wall-clock evidence, and update experiment notes; run acceptance gates only if train/eval outputs exist.' --watch-file /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.out --watch-file /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.err --watch-file /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0/train.csv --watch-file /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0/eval.csv > results/test_runs/codex_resume_watch/setsid_completion_7658406_20260504T0213.log 2>&1 < /dev/null"
tail -80 results/test_runs/codex_resume_watch/setsid_completion_7658406_20260504T0213.log
ps -u jl5824 -o pid,ppid,sid,stat,etime,cmd | rg 'resume_codex_on_state_change|sleep 900|7658406|setsid_completion_7658406_20260504T0213' || true
date '+%Y-%m-%dT%H:%M:%S %Z'
sacct -j 7658406 --format=JobID,JobName%40,Partition,Account,QOS,State,ExitCode,Elapsed,Timelimit,Start,End,AllocTRES,ReqTRES,NodeList -P
squeue -j 7658406 -o '%i|%T|%M|%L|%D|%R|%j'
find /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406 -maxdepth 7 -type f \( -name 'train.csv' -o -name 'eval.csv' -o -name 'config.json' \) -ls
ls -l results/slurm_logs/csf_ant_replay_recent_7658406_0.out results/slurm_logs/csf_ant_replay_recent_7658406_0.err
uv run python scripts/monitor_ant_csf_replay.py --run_dir /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0 --job_id 7658406 --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.out --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.err --output_json results/test_runs/replay_recent_7658406_monitor_completed_20260505T145233.json
uv run python scripts/check_replay_wallclock.py --job_id 7658406 --output_json results/test_runs/replay_recent_7658406_wallclock_20260505T145233.json
uv run python scripts/analyze_ant_csf_replay.py --candidate_run /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0 --require_goal_artifact_contract --output_json results/test_runs/replay_recent_7658406_gate_20260505T145233.json || true
uv run python scripts/analyze_ant_csf_replay_seeds.py --candidate_root /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406 --output_json results/test_runs/replay_recent_7658406_seed_matrix_20260505T145233.json || true
uv run python scripts/sync_replay_wandb.py /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406 --output_json results/test_runs/replay_recent_7658406_wandb_discovery_20260505T145233.json
uv run python scripts/sync_replay_wandb.py /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406 --sync --output_json results/test_runs/replay_recent_7658406_wandb_sync_20260505T145233.json
uv run python scripts/report_replay_goal_status.py --output_json results/test_runs/replay_goal_status_after_recent_completion_20260505T145233.json || true
mv /scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406 /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/experiments/
uv run python scripts/monitor_ant_csf_replay.py --run_dir /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0 --job_id 7658406 --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.out --log_path /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.err --output_json results/test_runs/replay_recent_7658406_monitor_archived_20260505T1520.json
uv run python scripts/analyze_ant_csf_replay.py --candidate_run /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0 --require_goal_artifact_contract --output_json results/test_runs/replay_recent_7658406_gate_archived_20260505T1520.json || true
uv run python scripts/analyze_ant_csf_replay_seeds.py --candidate_root /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/experiments/csf_ant_replay_recent_60m_7658406 --output_json results/test_runs/replay_recent_7658406_seed_matrix_archived_20260505T1520.json || true
uv run python scripts/sync_replay_wandb.py /scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/experiments/csf_ant_replay_recent_60m_7658406 --output_json results/test_runs/replay_recent_7658406_wandb_discovery_archived_20260505T1520.json
```

## SLURM job IDs

- `7658401`: post-update guarded test-only pseudo job; `sbatch --test-only` returned `0` and estimated start `2026-05-05T16:04:06`.
- `7658405`: test-only pseudo job run inside the guarded real-submission command; returned `0` and estimated start `2026-05-05T16:04:13`.
- `7658406`: real Ant-only CSF recent replay seed-0 array job. Initial scheduler state was `PENDING`; `scontrol show job` recorded `Account=eladgroup`, `Partition=pli`, `QOS=pli-low`, `Features=gpu80`, `TresPerNode=gres/gpu:1`, and `TimeLimit=12:00:00`. `squeue --start` estimated start `2026-05-05T07:30:00` on `della-k18g3`. Rechecked at `2026-05-04T01:03:41 EDT`; state remained `PENDING`, reason `Priority`, with the same start estimate. Rechecked at `2026-05-04T01:05:30 EDT`; state remained `PENDING`, reason `Priority`, with estimated start `2026-05-05T03:18:00` on `della-k13g3`. Rechecked at `2026-05-04T01:07:02 EDT`; state remained `PENDING`, reason `Priority`, with estimated start `2026-05-05T00:18:00` on `della-k18g2`. Rechecked at `2026-05-04T01:08:57 EDT`; state remained `PENDING`, reason `Priority`, with estimated start `2026-05-05T06:24:00` on `della-k16g1`. Rechecked at `2026-05-04T02:00:08 EDT`; state remained `PENDING`, reason `Priority`, with estimated start `2026-05-05T04:51:00` on `della-k13g3`. `sacct` showed `Partition=pli`, `Account=eladgroup`, `QOS=pli-low`, `Timelimit=12:00:00`, and requested TRES `billing=12,cpu=8,gres/gpu=1,mem=32000M,node=1`. Rechecked at `2026-05-04T02:04:51 EDT`; state remained `PENDING`, reason `Priority`, with estimated start `2026-05-05T03:09:00` on `della-k12g1`; `sacct` still showed the required `eladgroup`/`pli`/`pli-low` contract and no node assignment. Rechecked at `2026-05-04T02:11:26 EDT`; state remained `PENDING`, reason `Priority`, `sacct` still showed `Start=Unknown`, no allocation, the same `eladgroup`/`pli`/`pli-low` contract, and requested TRES `billing=12,cpu=8,gres/gpu=1,mem=32000M,node=1`; `squeue --start` estimated `2026-05-05T02:42:00` on `della-k16g2`.
- Completion check at `2026-05-05T14:52:33 EDT`: `sacct` shows `7658406_0` `COMPLETED`, exit code `0:0`, elapsed `04:40:05`, start `2026-05-04T21:45:42`, end `2026-05-05T02:25:47`, node `della-k15g1`, account `eladgroup`, partition `pli`, QOS `pli-low`, allocated TRES `billing=12,cpu=8,gres/gpu=1,mem=32000M,node=1`, and requested TRES matching that contract. `squeue` no longer has the job, as expected after completion.

## Results directories

- Candidate result directory after archival in the main worktree: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/experiments/csf_ant_replay_recent_60m_7658406`
- Original run directory before archival: `/scratch/gpfs/EHAZAN/jl5824/misl-recent/results/experiments/csf_ant_replay_recent_60m_7658406`
- Main-worktree guard outputs:
  - `results/test_runs/replay_submission_ready_recent_post_update.json`
  - `results/test_runs/replay_candidate_script_check_recent_post_update.json`
  - `results/test_runs/replay_submit_guard_recent_post_update_test_only.json`
  - `results/test_runs/replay_submit_guard_recent_post_update_submit.json`
  - `results/test_runs/replay_recent_7658406_monitor_initial.json`
  - `results/test_runs/replay_recent_7658406_monitor_pending_20260504T010341.json`
  - `results/test_runs/replay_recent_7658406_monitor_pending_20260504T010530.json`
  - `results/test_runs/replay_recent_7658406_monitor_pending_20260504T010702.json`
  - `results/test_runs/replay_recent_7658406_monitor_pending_20260504T010857.json`
  - `results/test_runs/replay_recent_7658406_monitor_pending_20260504T020008.json`
  - `results/test_runs/replay_recent_7658406_monitor_pending_20260504T020451.json`
  - `results/test_runs/replay_recent_7658406_monitor_pending_20260504T021126.json`
  - `results/test_runs/replay_goal_status_after_recent_submit.json`
  - `results/test_runs/codex_resume_watch/setsid.20260504T0206.log`
  - `results/test_runs/codex_resume_watch/detached.20260504T021213.log`
  - `results/test_runs/codex_resume_watch/setsid_completion_7658406_20260504T0213.log`
  - `results/test_runs/replay_recent_7658406_monitor_completed_20260505T145233.json`
  - `results/test_runs/replay_recent_7658406_wallclock_20260505T145233.json`
  - `results/test_runs/replay_recent_7658406_gate_20260505T145233.json`
  - `results/test_runs/replay_recent_7658406_seed_matrix_20260505T145233.json`
  - `results/test_runs/replay_recent_7658406_wandb_discovery_20260505T145233.json`
  - `results/test_runs/replay_recent_7658406_wandb_sync_20260505T145233.json`
  - `results/test_runs/replay_goal_status_after_recent_completion_20260505T145233.json`
  - `results/test_runs/replay_recent_7658406_monitor_archived_20260505T1520.json`
  - `results/test_runs/replay_recent_7658406_gate_archived_20260505T1520.json`
  - `results/test_runs/replay_recent_7658406_seed_matrix_archived_20260505T1520.json`
  - `results/test_runs/replay_recent_7658406_wandb_discovery_archived_20260505T1520.json`

## Autonomous watcher

- Started an autonomous watcher for session `019df190-c7d5-7d22-b301-a9100d9e88d1` on the expected stdout, stderr, `train.csv`, and `eval.csv` paths.
- The first `scripts/resume_codex_on_state_change.sh --detach ...` invocation returned `status=detached pid=1693409 log=results/test_runs/codex_resume_watch/detached.20260504T020110.log`, but that process did not remain resident in this execution environment.
- A foreground baseline pass recorded the initial missing-file state, then the watcher was relaunched under `setsid -f` with the same `resume_codex_on_state_change.sh` contract and `poll-seconds=900`, `min-interval-seconds=900`, and `metadata-only`.
- Verified resident watcher process at `2026-05-04T02:06 EDT`: parent `bash -lc`, child `bash scripts/resume_codex_on_state_change.sh ...`, and child `sleep 900` were running. Watcher log `results/test_runs/codex_resume_watch/setsid.20260504T0206.log` showed `status=no_change`.
- Rechecked resident watcher around `2026-05-04T02:05 EDT`; the parent `bash -lc`, child watcher script, and `sleep 900` were still running, and the watcher log still showed `status=no_change`.
- Per the updated watcher contract, old watcher processes were intentionally absent at the `2026-05-04T02:11:26 EDT` handoff check. A fresh watcher was launched for current session `019df19b-d9ff-7721-aad6-b21eb4df99e9` with `--job-id 7658406 --resume-on-completion`, plus the expected stdout, stderr, `train.csv`, and `eval.csv` paths.
- Plain `--detach` returned `status=detached pid=1778807 log=results/test_runs/codex_resume_watch/detached.20260504T021213.log`, but again did not remain resident. The same updated watcher contract was relaunched under `setsid -f`; verified at `2026-05-04T02:12 EDT` with parent PID `1783196`, watcher PID `1783460`, and `sleep 900` PID `1783486`. Watcher log `results/test_runs/codex_resume_watch/setsid_completion_7658406_20260504T0213.log` shows `status=initialized baseline recorded; no resume on first observation`.
- Completion handoff check at `2026-05-05T14:52:33 EDT` found no remaining `resume_codex_on_state_change.sh` or `sleep 900` watcher process for job `7658406`.

## SLURM logs

- Actual stdout path from `scontrol`: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.out`
- Actual stderr path from `scontrol`: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/slurm_logs/csf_ant_replay_recent_7658406_0.err`
- Note: the script writes training artifacts under `/scratch/gpfs/EHAZAN/jl5824/misl-recent`, but relative `#SBATCH --output/--error` paths were resolved against the submission workdir `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax`.
- Completion sizes: stdout `123` bytes, stderr `11,504,376` bytes. Monitor pattern checks found no configured error-pattern matches in either log.

## Wandb offline directories and sync status

- Offline run directory after archival: `/scratch/gpfs/EHAZAN/jl5824/misl-in-jax/results/experiments/csf_ant_replay_recent_60m_7658406/runs/ant/csf/seed_0/wandb/offline-run-20260504_214557-nfgulb44`
- Run metadata: entity `joshua-lin`, project `misl-in-jax`, group `csf_ant_replay_recent_60m_7658406`, run ID `nfgulb44`, run name `ant-csf-seed0`.
- Sync status: synced successfully with `uv run python scripts/sync_replay_wandb.py ... --sync`; wandb reported `https://wandb.ai/joshua-lin/misl-in-jax/runs/nfgulb44`.

## Metric table

| Run | Seed(s) | Step | `evaluation/pretraining.num_unique_states` | AUC | 90% step | 95% step | Wall clock |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| Baseline `ant_halfcheetah_60m_6677654` CSF Ant | 0 | 60,000,000 | 2856.0 | 139,997,800,000 | 19,100,000 | 26,900,000 | 06:53:59 SLURM elapsed |
| Recent candidate `7658406` | 0 | 60,000,000 | 21.0 | 44,012,850,000 | Not reached | Not reached | 04:40:05 SLURM elapsed |

## Wall-clock comparison against baseline

The submitted job was capped at `12:00:00` and completed in `04:40:05` according to `sacct`, so it passes the wall-clock hard limit and is faster than the baseline `06:53:59` elapsed reference. The candidate `train.csv` reports `time/total_time=16783.468688488007` seconds and derived throughput `3574.946` steps/second, versus baseline `time/total_time=24800.52053117752` seconds and derived throughput `2419.304` steps/second. This speedup does not make the candidate acceptable because final coverage collapses.

## Decision

Rejected after seed 0. The completed run satisfies the artifact contract, reaches final eval step `60,000,000`, has no monitor-detected NaNs, stale CSVs, failed evals, or configured log error-pattern matches, and passes the SLURM wall-clock/resource gate. It fails the replay acceptance gates decisively: final coverage is `21.0`, only `0.735%` of the matched Ant baseline final coverage `2856.0` and far below the required `2713.2` 95% floor; it never reaches 90% or 95% of baseline final coverage, so the sample-efficiency gate also fails. Do not submit seeds `1` or `2` for this hypothesis unless the replay method is changed.
