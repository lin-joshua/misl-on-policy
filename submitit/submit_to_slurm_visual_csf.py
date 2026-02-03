import os
from pathlib import Path
from datetime import datetime
import platform

import submitit


def main():
    cluster_name = platform.node().split('-')[0]
    if cluster_name == 'adroit':
        log_root_dir = '/home/cz8792/network'
        partition = 'gpu'
        account = None
    elif cluster_name == 'della':
        log_root_dir = '/home/cz8792/gpfs'
        partition = 'gpu-test'
        account = None
    elif cluster_name in ['soak.cs.princeton.edu', 'wash.cs.princeton.edu',
                          'rinse.cs.princeton.edu', 'spin.cs.princeton.edu']:
        log_root_dir = '/n/fs/rl-chongyiz'
        partition = None
        account = 'pnlp'
    elif cluster_name == 'neuronic.cs.princeton.edu':
        log_root_dir = '/n/fs/prl-chongyiz'
        partition = 'all'
        account = None
    else:
        raise NotImplementedError

    executor = submitit.AutoExecutor(folder="/tmp/submitit_logs")  # this path is not actually used.
    executor.update_parameters(
        slurm_name="visual_csf",
        slurm_time=int(20 * 60),  # minute
        slurm_partition=partition,
        slurm_account=account,
        slurm_nodes=1,
        slurm_ntasks_per_node=1,  # tasks can share nodes
        slurm_cpus_per_task=8,
        slurm_mem="64G",
        slurm_gpus_per_node=1,
        slurm_stderr_to_stdout=True,
        slurm_array_parallelism=20,
    )

    with executor.batch():  # job array
        for env_name in ["visual-cube-single-v0", "visual-cube-double-v0"]:
            for train_steps in [1_000_000]:
                for coord_rounding_decimals in [2]:
                    for discount in [0.99]:
                        for repr_layer_norm in [True]:
                            for sf_layer_norm in [True]:
                                for actor_layer_norm in [True, False]:
                                    for normalize_repr in [False, True]:
                                        for latent_dim in [2, 64, 512]:
                                            for logsumexp_coef in [1.0, 3.0, 5.0, 10.0, 20.0]:
                                                for backup_entropy in [True, False]:
                                                    for normalize_q_loss in [True, False]:
                                                        for seed in [10, 20]:
                                                            exp_name = f"{datetime.today().strftime('%Y%m%d')}_csf_{env_name}_train_steps={train_steps}_coord_dec={coord_rounding_decimals}_discount={discount}_repr_ln={repr_layer_norm}_sf_ln={sf_layer_norm}_actor_ln={actor_layer_norm}_norm_repr={normalize_repr}_latent_dim={latent_dim}_logsumexp_coef={logsumexp_coef}_backup_entropy={backup_entropy}_norm_q={normalize_q_loss}"
                                                            log_dir = os.path.expanduser(
                                                                f"{log_root_dir}/exp_logs/misl_logs/csf/{exp_name}/{seed}")

                                                            # change the log folder of slurm executor
                                                            submitit_log_dir = os.path.join(os.path.dirname(log_dir),
                                                                                            'submitit')
                                                            executor._executor.folder = Path(
                                                                submitit_log_dir).expanduser().absolute()

                                                            cmds = f"""
                                                                unset PYTHONPATH;
                                                                source $HOME/.zshrc;
                                                                conda activate ogbench;
                                                                which python;
                                                                echo $CONDA_PREFIX;
                
                                                                echo job_id: $SLURM_ARRAY_JOB_ID;
                                                                echo task_id: $SLURM_ARRAY_TASK_ID;
                                                                squeue -j $SLURM_JOB_ID -o "%.18i %.9P %.8j %.8u %.2t %.6D %.5C %.11m %.11l %.12N";
                                                                echo seed: {seed};
                
                                                                export PROJECT_DIR=$PWD;
                                                                export PYTHONPATH=$HOME/research/misl-in-jax;
                                                                export PATH="$PATH":"$CONDA_PREFIX"/bin;
                                                                export CUDA_VISIBLE_DEVICES=0;
                                                                export MUJOCO_GL=egl;
                                                                export PYOPENGL_PLATFORM=egl;
                                                                export EGL_DEVICE_ID=0;
                                                                source $HOME/env_vars.sh;
                                                                export D4RL_SUPPRESS_IMPORT_ERROR=1;
                                                                export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:$HOME/.mujoco/mujoco210/bin:/usr/lib/nvidia;
                                                                export XLA_FLAGS=--xla_gpu_triton_gemm_any=true;
                
                                                                rm -rf {log_dir};
                                                                mkdir -p {log_dir};
                                                                python $PROJECT_DIR/main_online.py \
                                                                    --enable_wandb=1 \
                                                                    --wandb_mode=offline \
                                                                    --env_name={env_name} \
                                                                    --train_steps={train_steps} \
                                                                    --buffer_size=500_000 \
                                                                    --coord_rounding_decimals={coord_rounding_decimals} \
                                                                    --log_interval=5_000 \
                                                                    --eval_interval=100_000 \
                                                                    --save_interval=1_000_000 \
                                                                    --eval_episodes=50 \
                                                                    --frame_stack=3 \
                                                                    --p_aug=0.5 \
                                                                    --agent=agents/csf.py \
                                                                    --agent.batch_size=256 \
                                                                    --agent.discount={discount} \
                                                                    --agent.repr_layer_norm={repr_layer_norm} \
                                                                    --agent.sf_layer_norm={sf_layer_norm} \
                                                                    --agent.actor_layer_norm={actor_layer_norm} \
                                                                    --agent.normalize_repr={normalize_repr} \
                                                                    --agent.latent_dim={latent_dim} \
                                                                    --agent.logsumexp_coef={logsumexp_coef} \
                                                                    --agent.backup_entropy={backup_entropy} \
                                                                    --agent.normalize_q_loss={normalize_q_loss} \
                                                                    --agent.encoder=impala_small \
                                                                    --seed={seed} \
                                                                    --save_dir={log_dir} \
                                                                2>&1 | tee {log_dir}/stream.log;
                
                                                                export SUBMITIT_RECORD_FILENAME={log_dir}/submitit_"$SLURM_ARRAY_JOB_ID"_"$SLURM_ARRAY_TASK_ID".txt;
                                                                echo "{submitit_log_dir}/"$SLURM_ARRAY_JOB_ID"_"$SLURM_ARRAY_TASK_ID"_submitted.pkl" >> "$SUBMITIT_RECORD_FILENAME";
                                                                echo "{submitit_log_dir}/"$SLURM_ARRAY_JOB_ID"_submission.sh" >> "$SUBMITIT_RECORD_FILENAME";
                                                                echo "{submitit_log_dir}/"$SLURM_ARRAY_JOB_ID"_"$SLURM_ARRAY_TASK_ID"_0_log.out" >> "$SUBMITIT_RECORD_FILENAME";
                                                                echo "{submitit_log_dir}/"$SLURM_ARRAY_JOB_ID"_"$SLURM_ARRAY_TASK_ID"_0_result.pkl" >> "$SUBMITIT_RECORD_FILENAME";
                                                            """

                                                            cmd_func = submitit.helpers.CommandFunction([
                                                                "/bin/zsh", "-c",
                                                                cmds,
                                                            ], verbose=True)

                                                            executor.submit(cmd_func)


if __name__ == "__main__":
    main()
