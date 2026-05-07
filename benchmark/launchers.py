from __future__ import annotations

import csv
from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from typing import Any

from benchmark.aggregate import aggregate_benchmark
from benchmark.engine import RunConfig
from benchmark.plotting import generate_benchmark_plots

JOB_MATRIX_NAME = 'job_matrix.json'
LAUNCHER_STATE_NAME = 'launcher_state.json'
SLURM_ARRAY_JOBS_NAME = 'slurm_array_jobs.json'
SLURM_WRAPPER_NAME = 'slurm_array_runner.py'


@dataclass(frozen=True)
class BenchmarkJob:
    env: str
    agent: str
    seed: int
    run_dir: str
    run_config_path: str

    @property
    def label(self):
        return f'{self.env}/{self.agent}/seed_{self.seed}'

    @property
    def run_path(self):
        return Path(self.run_dir)

    @property
    def eval_path(self):
        return self.run_path / 'eval.csv'

    def key(self):
        return (self.env, self.agent, self.seed)


@dataclass
class LocalProcessHandle:
    job: BenchmarkJob
    process: Any
    stdout_handle: Any
    stderr_handle: Any
    slot_index: int


def manifest_path(benchmark_dir: Path):
    return benchmark_dir / 'manifest.json'


def job_matrix_path(benchmark_dir: Path):
    return benchmark_dir / JOB_MATRIX_NAME


def launcher_state_path(benchmark_dir: Path):
    return benchmark_dir / LAUNCHER_STATE_NAME


def _timestamp():
    return datetime.now().isoformat()


def _read_json(path: Path):
    return json.loads(path.read_text())


def _write_json(path: Path, payload: dict[str, Any]):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def load_manifest(benchmark_dir: Path):
    path = manifest_path(benchmark_dir)
    if not path.exists():
        return None
    return _read_json(path)


def write_manifest(benchmark_dir: Path, manifest: dict[str, Any]):
    _write_json(manifest_path(benchmark_dir), manifest)


def load_job_matrix(benchmark_dir: Path):
    path = job_matrix_path(benchmark_dir)
    if not path.exists():
        return None
    payload = _read_json(path)
    return [BenchmarkJob(**job) for job in payload['jobs']]


def write_job_matrix(benchmark_dir: Path, jobs):
    _write_json(
        job_matrix_path(benchmark_dir),
        {
            'created_at': _timestamp(),
            'jobs': [asdict(job) for job in jobs],
        },
    )


def load_launcher_state(benchmark_dir: Path):
    path = launcher_state_path(benchmark_dir)
    if not path.exists():
        return None
    return _read_json(path)


def write_launcher_state(benchmark_dir: Path, state: dict[str, Any]):
    payload = dict(state)
    payload['updated_at'] = _timestamp()
    _write_json(launcher_state_path(benchmark_dir), payload)


def parse_devices(raw_value: str | None):
    if raw_value is None:
        return []
    return [item.strip() for item in raw_value.split(',') if item.strip()]


def materialize_jobs(
    benchmark_dir: Path,
    *,
    env_ids,
    agent_ids,
    seeds,
    train_steps: int,
    seed_steps: int,
    eval_interval: int,
    eval_episodes: int,
    wandb_enabled: bool = False,
    wandb_project: str | None = None,
    wandb_entity: str | None = None,
    wandb_group: str | None = None,
    wandb_mode: str = 'online',
    wandb_tags: tuple[str, ...] = (),
    agent_config_overrides: dict[str, Any] | None = None,
    agent_config_overrides_by_agent: dict[str, dict[str, Any]] | None = None,
):
    jobs = []
    for env_id in env_ids:
        for agent_id in agent_ids:
            for seed in seeds:
                run_dir = benchmark_dir / 'runs' / env_id / agent_id / f'seed_{seed}'
                run_agent_config_overrides = None
                agent_specific_overrides = None
                if agent_config_overrides_by_agent:
                    agent_specific_overrides = agent_config_overrides_by_agent.get(agent_id)
                if agent_config_overrides or agent_specific_overrides:
                    run_agent_config_overrides = {}
                    if agent_config_overrides:
                        run_agent_config_overrides.update(agent_config_overrides)
                    if agent_specific_overrides:
                        run_agent_config_overrides.update(agent_specific_overrides)
                run_config = RunConfig(
                    agent_id=agent_id,
                    env_id=env_id,
                    seed=seed,
                    run_dir=str(run_dir),
                    train_steps=train_steps,
                    seed_steps=seed_steps,
                    eval_interval=eval_interval,
                    eval_episodes=eval_episodes,
                    wandb_enabled=wandb_enabled,
                    wandb_project=wandb_project,
                    wandb_entity=wandb_entity,
                    wandb_group=wandb_group or benchmark_dir.name,
                    wandb_name=f'{env_id}-{agent_id}-seed{seed}',
                    wandb_tags=tuple(wandb_tags),
                    wandb_mode=wandb_mode,
                    agent_config_overrides=run_agent_config_overrides,
                )
                run_dir.mkdir(parents=True, exist_ok=True)
                run_config_path = run_dir / 'run_config.request.json'
                run_config_path.write_text(json.dumps(asdict(run_config), indent=2))
                jobs.append(
                    BenchmarkJob(
                        env=env_id,
                        agent=agent_id,
                        seed=seed,
                        run_dir=str(run_dir),
                        run_config_path=str(run_config_path),
                    )
                )

    write_job_matrix(benchmark_dir, jobs)
    return jobs


def _read_csv_rows(path: Path):
    with path.open() as f:
        return list(csv.DictReader(f))


def inspect_job_output(job: BenchmarkJob, target_train_steps: int):
    if not job.eval_path.exists():
        return {
            'state': 'missing',
            'last_step': None,
            'eval_path': str(job.eval_path),
        }

    rows = _read_csv_rows(job.eval_path)
    if not rows:
        return {
            'state': 'empty',
            'last_step': None,
            'eval_path': str(job.eval_path),
        }

    last_step = int(float(rows[-1]['step']))
    return {
        'state': 'complete' if last_step >= target_train_steps else 'incomplete',
        'last_step': last_step,
        'eval_path': str(job.eval_path),
    }


def filter_pending_jobs(jobs, target_train_steps: int):
    pending_jobs = []
    for job in jobs:
        if inspect_job_output(job, target_train_steps)['state'] != 'complete':
            pending_jobs.append(job)
    return pending_jobs


def launch_local_jobs(
    jobs,
    *,
    max_concurrent_runs: int,
    devices,
    main_script_path: Path,
    cwd: Path,
):
    if not jobs:
        return

    if devices:
        slot_devices = devices[: min(max_concurrent_runs, len(devices))]
    else:
        slot_devices = [None] * max_concurrent_runs

    available_slots = deque(range(len(slot_devices)))
    pending_jobs = deque(jobs)
    active_jobs = {}
    failures = []
    stop_launching = False

    while pending_jobs or active_jobs:
        while pending_jobs and available_slots and not stop_launching:
            slot_index = available_slots.popleft()
            job = pending_jobs.popleft()
            active_jobs[slot_index] = _spawn_local_job(
                job,
                slot_index=slot_index,
                device=slot_devices[slot_index],
                main_script_path=main_script_path,
                cwd=cwd,
            )

        if not active_jobs:
            break

        time.sleep(0.1)
        for slot_index in sorted(list(active_jobs)):
            handle = active_jobs[slot_index]
            return_code = handle.process.poll()
            if return_code is None:
                continue

            handle.stdout_handle.close()
            handle.stderr_handle.close()
            del active_jobs[slot_index]
            available_slots.append(slot_index)

            if return_code != 0:
                failures.append(
                    {
                        'job': handle.job,
                        'return_code': return_code,
                        'stderr_path': str(handle.job.run_path / 'launcher.stderr.log'),
                    }
                )
                stop_launching = True

    if failures:
        raise RuntimeError(_format_local_failures(failures))


def _spawn_local_job(job: BenchmarkJob, *, slot_index: int, device: str | None, main_script_path: Path, cwd: Path):
    job.run_path.mkdir(parents=True, exist_ok=True)
    stdout_handle = (job.run_path / 'launcher.stdout.log').open('w')
    stderr_handle = (job.run_path / 'launcher.stderr.log').open('w')

    env = os.environ.copy()
    if device is not None:
        env['CUDA_VISIBLE_DEVICES'] = device
        env.setdefault('JAX_PLATFORMS', 'cuda')
        env['XLA_PYTHON_CLIENT_PREALLOCATE'] = 'false'
    elif 'JAX_PLATFORMS' not in env and 'CUDA_VISIBLE_DEVICES' not in env:
        # Local benchmark jobs without an explicit device selection should not
        # accidentally probe a partially configured CUDA runtime.
        env['JAX_PLATFORMS'] = 'cpu'

    process = subprocess.Popen(
        [
            sys.executable,
            str(main_script_path),
            '--_mode',
            'single_run',
            '--_run_config_path',
            job.run_config_path,
        ],
        cwd=cwd,
        env=env,
        stdout=stdout_handle,
        stderr=stderr_handle,
        text=True,
    )

    return LocalProcessHandle(
        job=job,
        process=process,
        stdout_handle=stdout_handle,
        stderr_handle=stderr_handle,
        slot_index=slot_index,
    )


def _format_local_failures(failures):
    lines = ['Local benchmark launch failed for one or more runs:']
    for failure in failures:
        job = failure['job']
        lines.append(
            f'- {job.label} exited with code {failure["return_code"]}. '
            f'See {failure["stderr_path"]}.'
        )
    return '\n'.join(lines)


def submit_slurm_array(
    jobs,
    *,
    benchmark_dir: Path,
    main_script_path: Path,
    cwd: Path,
    max_concurrent_runs: int,
    partition: str,
    time_limit: str,
    cpus_per_task: int,
    gpus_per_task: int,
    account: str | None,
    mem: str | None,
):
    array_jobs_path = benchmark_dir / SLURM_ARRAY_JOBS_NAME
    wrapper_path = benchmark_dir / SLURM_WRAPPER_NAME
    sbatch_log_dir = benchmark_dir / 'slurm_logs'
    sbatch_log_dir.mkdir(parents=True, exist_ok=True)

    _write_json(
        array_jobs_path,
        {
            'created_at': _timestamp(),
            'jobs': [asdict(job) for job in jobs],
        },
    )
    wrapper_path.write_text(
        _build_slurm_wrapper(
            array_jobs_path=array_jobs_path,
            main_script_path=main_script_path,
            cwd=cwd,
        )
    )
    wrapper_path.chmod(0o755)

    state = {
        'launcher': 'slurm',
        'submitted_at': _timestamp(),
        'job_id': None,
        'array_size': len(jobs),
        'max_concurrent_runs': max_concurrent_runs,
        'array_jobs_path': str(array_jobs_path),
        'wrapper_path': str(wrapper_path),
        'resources': {
            'partition': partition,
            'time': time_limit,
            'cpus_per_task': cpus_per_task,
            'gpus_per_task': gpus_per_task,
            'account': account,
            'mem': mem,
        },
    }

    if not jobs:
        write_launcher_state(benchmark_dir, state)
        return state

    command = [
        'sbatch',
        f'--array=0-{len(jobs) - 1}%{max_concurrent_runs}',
        f'--partition={partition}',
        f'--time={time_limit}',
        f'--cpus-per-task={cpus_per_task}',
        f'--gpus-per-task={gpus_per_task}',
        f'--output={sbatch_log_dir / "slurm-%A_%a.out"}',
        f'--error={sbatch_log_dir / "slurm-%A_%a.err"}',
        str(wrapper_path),
    ]
    if account:
        command.insert(-1, f'--account={account}')
    if mem:
        command.insert(-1, f'--mem={mem}')

    completed = subprocess.run(
        command,
        cwd=cwd,
        check=True,
        capture_output=True,
        text=True,
    )
    match = re.search(r'Submitted batch job (\d+)', completed.stdout)
    if match is None:
        raise RuntimeError(f'Unable to parse SLURM job id from sbatch output: {completed.stdout.strip()}')

    state['job_id'] = match.group(1)
    write_launcher_state(benchmark_dir, state)
    return state


def _build_slurm_wrapper(*, array_jobs_path: Path, main_script_path: Path, cwd: Path):
    return f"""#!{sys.executable}
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

ARRAY_JOBS_PATH = Path({str(array_jobs_path)!r})
MAIN_SCRIPT_PATH = Path({str(main_script_path)!r})
WORKDIR = Path({str(cwd)!r})


def main():
    task_id = os.environ.get('SLURM_ARRAY_TASK_ID')
    if task_id is None:
        raise SystemExit('Expected SLURM_ARRAY_TASK_ID to be set.')

    jobs = json.loads(ARRAY_JOBS_PATH.read_text())['jobs']
    index = int(task_id)
    if index < 0 or index >= len(jobs):
        raise SystemExit(f'Invalid SLURM_ARRAY_TASK_ID: {{task_id}}')

    job = jobs[index]
    run_dir = Path(job['run_dir'])
    run_dir.mkdir(parents=True, exist_ok=True)
    stdout_path = run_dir / 'slurm.stdout.log'
    stderr_path = run_dir / 'slurm.stderr.log'

    command = [
        sys.executable,
        str(MAIN_SCRIPT_PATH),
        '--_mode',
        'single_run',
        '--_run_config_path',
        str(job['run_config_path']),
    ]

    with stdout_path.open('w') as stdout_handle, stderr_path.open('w') as stderr_handle:
        completed = subprocess.run(
            command,
            cwd=WORKDIR,
            stdout=stdout_handle,
            stderr=stderr_handle,
            text=True,
        )
    raise SystemExit(completed.returncode)


if __name__ == '__main__':
    main()
"""


def query_slurm_job_states(job_id: str):
    completed = subprocess.run(
        [
            'sacct',
            '-n',
            '-P',
            '-j',
            job_id,
            '--format=JobIDRaw,State,ExitCode',
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    task_states = {}
    for raw_line in completed.stdout.splitlines():
        if not raw_line.strip():
            continue
        raw_job_id, state, exit_code = (raw_line.split('|') + ['', '', ''])[:3]
        task_index = _extract_slurm_task_index(job_id, raw_job_id)
        if task_index is None:
            continue
        task_states[task_index] = {
            'state': state,
            'exit_code': exit_code,
        }
    return task_states


def _extract_slurm_task_index(job_id: str, raw_job_id: str):
    match = re.match(rf'^{re.escape(job_id)}[._](\d+)$', raw_job_id)
    if match is None:
        return None
    return int(match.group(1))


def aggregate_and_validate(benchmark_dir: Path, manifest: dict[str, Any], jobs, launcher_state=None):
    curve_rows, final_rows = aggregate_benchmark(
        str(benchmark_dir),
        manifest['envs'],
        manifest['agents'],
        manifest['seeds'],
    )
    generate_benchmark_plots(str(benchmark_dir), manifest['envs'], manifest['agents'], curve_rows)

    report = collect_job_report(
        jobs,
        target_train_steps=manifest['train_steps'],
        launcher_state=launcher_state,
    )
    if report['missing'] or report['empty'] or report['incomplete']:
        raise RuntimeError(_format_collect_report(report))
    return curve_rows, final_rows


def collect_job_report(jobs, *, target_train_steps: int, launcher_state=None):
    slurm_status_by_job = _load_slurm_status_by_job(launcher_state)
    report = {
        'complete': [],
        'missing': [],
        'empty': [],
        'incomplete': [],
    }

    for job in jobs:
        status = inspect_job_output(job, target_train_steps)
        entry = {
            'job': job,
            'eval_path': status['eval_path'],
            'last_step': status['last_step'],
        }
        if job.key() in slurm_status_by_job:
            entry['slurm_state'] = slurm_status_by_job[job.key()]
        report[status['state']].append(entry)

    return report


def _load_slurm_status_by_job(launcher_state):
    if not launcher_state or launcher_state.get('launcher') != 'slurm':
        return {}

    job_id = launcher_state.get('job_id')
    array_jobs_path = launcher_state.get('array_jobs_path')
    if not job_id or not array_jobs_path:
        return {}

    array_jobs_file = Path(array_jobs_path)
    if not array_jobs_file.exists():
        return {}

    try:
        task_states = query_slurm_job_states(job_id)
    except (FileNotFoundError, subprocess.CalledProcessError):
        return {}

    array_jobs = [BenchmarkJob(**job) for job in _read_json(array_jobs_file)['jobs']]
    status_by_job = {}
    for index, job in enumerate(array_jobs):
        if index in task_states:
            status_by_job[job.key()] = task_states[index]
    return status_by_job


def _format_collect_report(report):
    lines = ['Benchmark outputs are incomplete after aggregation. Partial aggregates and plots were written.']
    for name in ('missing', 'empty', 'incomplete'):
        entries = report[name]
        if not entries:
            continue
        lines.append(f'{name.capitalize()} runs:')
        for entry in entries:
            job = entry['job']
            detail = f'- {job.label} ({entry["eval_path"]})'
            if entry['last_step'] is not None:
                detail += f' last_step={entry["last_step"]}'
            slurm_state = entry.get('slurm_state')
            if slurm_state is not None:
                detail += f' slurm_state={slurm_state["state"]}'
            lines.append(detail)
    return '\n'.join(lines)
