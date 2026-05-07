# Experiments

2026-05-03 artifact-audit: Audited existing Ant CSF result artifacts against the canonical 60M baseline and recorded the current SLURM QOS blocker for new candidate runs. See experiments/2026-05-03_artifact-audit.md.
2026-05-03 completion-audit: Mapped every active `goal.md` requirement to the current artifacts and identified the remaining blocked acceptance gates. See experiments/2026-05-03_completion-audit.md.
2026-05-03 gate-checker: Added a reusable Ant CSF replay gate checker for final coverage, AUC, sample-efficiency thresholds, and train-time metrics. See experiments/2026-05-03_gate-checker.md.
2026-05-03 monitor-tool: Added a reusable Ant CSF replay run monitor for CSV progress, NaNs, log error patterns, stale outputs, throughput, and optional SLURM status. See experiments/2026-05-03_monitor-tool.md.
2026-05-03 slurm-access-check: Added a guardrail script that checks whether `eladgroup` exposes the required `pli-short` QOS before another real candidate submission is attempted. See experiments/2026-05-03_slurm-access-check.md.
2026-05-03 slurm-script-check: Added a guardrail script that checks dedicated Ant CSF replay SLURM scripts against the required account, QOS, GPU, wandb, and Ant-only CSF settings. See experiments/2026-05-03_slurm-script-check.md.
2026-05-03 submission-readiness: Added a combined readiness report that checks live QOS access plus candidate script contracts and blocks submission until both pass. See experiments/2026-05-03_submission-readiness.md.
2026-05-03 submit-guard: Added a guarded submit helper that refuses to call `sbatch` until readiness passes and always runs `sbatch --test-only` before a real submission. See experiments/2026-05-03_submit-guard.md.
2026-05-03 seed-matrix-analyzer: Added a required-seeds analyzer for Ant CSF replay candidates that aggregates seeds 0,1,2 and reports missing external acceptance evidence. See experiments/2026-05-03_seed-matrix-analyzer.md.
2026-05-03 wandb-sync-helper: Added a dry-run-first wandb offline sync helper for replay experiment runs. See experiments/2026-05-03_wandb-sync-helper.md.
2026-05-03 wallclock-check: Added a sacct-based wall-clock and SLURM resource-contract checker for replay candidate jobs. See experiments/2026-05-03_wallclock-check.md.
2026-05-03 goal-status-report: Added a compact status report that summarizes generated verifier outputs and the remaining replay-goal blocker. See experiments/2026-05-03_goal-status-report.md.
2026-05-04 slurm-qos-root-cause: Documented why `eladgroup` with `pli-short` is blocked: the live association exposes only `pli-low` for that account. See experiments/2026-05-04_slurm-qos-root-cause.md.
2026-05-04 pli-low-helper-update: Updated replay submission guardrails and candidate SLURM scripts to use the now-authorized `eladgroup`/`pli`/`pli-low` path, then verified live readiness without submitting. See experiments/2026-05-04_pli-low-helper-update.md.
2026-05-04 recent-seed0-submit: Ran the guarded post-update test-only path for the Ant-only CSF recent replay candidate, submitted seed 0 as SLURM job `7658406`, and rejected the candidate after the completed 60M run collapsed to final Ant coverage `21.0` versus baseline `2856.0`. See experiments/2026-05-04_recent-seed0-submit.md.
2026-05-05 sfdisagree: Tested CSF-only successor-feature ensemble-disagreement replay on Ant; the best revised seed-0 attempt timed out at `47.4M` steps with final observed coverage `13.0`, so the candidate is rejected. See experiments/2026-05-05_sfdisagree.md.
2026-05-05 sfdisagree: Added an Ant-only CSF replay candidate that samples from a 0.75 uniform and 0.25 capped current-SF Q-head disagreement priority mixture. See experiments/2026-05-05_sfdisagree.md.
