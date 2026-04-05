import os
import tempfile
from datetime import datetime
from collections import defaultdict

import absl.flags as flags
import ml_collections
import numpy as np
import wandb
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance


class CsvLogger:
    """CSV logger for logging metrics to a CSV file."""

    def __init__(self, path):
        self.path = path
        self.header = None
        self.file = None
        self.disallowed_types = (wandb.Image, wandb.Video, wandb.Histogram)

    def log(self, row, step):
        row['step'] = step
        if self.file is None:
            self.file = open(self.path, 'w')
            if self.header is None:
                self.header = [k for k, v in row.items() if not isinstance(v, self.disallowed_types)]
                self.file.write(','.join(self.header) + '\n')
            filtered_row = {k: v for k, v in row.items() if not isinstance(v, self.disallowed_types)}
            self.file.write(','.join([str(filtered_row.get(k, '')) for k in self.header]) + '\n')
        else:
            filtered_row = {k: v for k, v in row.items() if not isinstance(v, self.disallowed_types)}
            self.file.write(','.join([str(filtered_row.get(k, '')) for k in self.header]) + '\n')
        self.file.flush()

    def close(self):
        if self.file is not None:
            self.file.close()


def get_exp_name(seed):
    """Return the experiment name."""
    exp_name = ''
    exp_name += f'sd{seed:03d}_'
    if 'SLURM_JOB_ID' in os.environ:
        exp_name += f's_{os.environ["SLURM_JOB_ID"]}.'
    if 'SLURM_PROCID' in os.environ:
        exp_name += f'{os.environ["SLURM_PROCID"]}.'
    exp_name += f'{datetime.now().strftime("%Y%m%d_%H%M%S")}'

    return exp_name


def get_flag_dict():
    """Return the dictionary of flags."""
    flag_dict = {k: getattr(flags.FLAGS, k) for k in flags.FLAGS if '.' not in k}
    for k in flag_dict:
        if isinstance(flag_dict[k], ml_collections.ConfigDict):
            flag_dict[k] = flag_dict[k].to_dict()
    return flag_dict


def setup_wandb(
    wandb_output_dir=tempfile.mkdtemp(),
    entity=None,
    project='project',
    group=None,
    name=None,
    mode='online',
):
    """Set up Weights & Biases for logging."""
    tags = [group] if group is not None else None

    init_kwargs = dict(
        config=get_flag_dict(),
        project=project,
        entity=entity,
        tags=tags,
        group=group,
        dir=wandb_output_dir,
        name=name,
        settings=wandb.Settings(
            start_method='thread',
            _disable_stats=False,
        ),
        mode=mode,
        save_code=True,
    )

    run = wandb.init(**init_kwargs)

    return run


def reshape_video(v, n_cols=None):
    """Helper function to reshape videos."""
    if v.ndim == 4:
        v = v[None,]

    _, t, h, w, c = v.shape

    if n_cols is None:
        # Set n_cols to the square root of the number of videos.
        n_cols = np.ceil(np.sqrt(v.shape[0])).astype(int)
    if v.shape[0] % n_cols != 0:
        len_addition = n_cols - v.shape[0] % n_cols
        v = np.concatenate((v, np.zeros(shape=(len_addition, t, h, w, c))), axis=0)
    n_rows = v.shape[0] // n_cols

    v = np.reshape(v, newshape=(n_rows, n_cols, t, h, w, c))
    v = np.transpose(v, axes=(2, 5, 0, 3, 1, 4))
    v = np.reshape(v, newshape=(t, c, n_rows * h, n_cols * w))

    return v


def get_wandb_video(renders=None, n_cols=None, fps=15):
    """Return a Weights & Biases video.

    It takes a list of videos and reshapes them into a single video with the specified number of columns.

    Args:
        renders: List of videos. Each video should be a numpy array of shape (t, h, w, c).
        n_cols: Number of columns for the reshaped video. If None, it is set to the square root of the number of videos.
    """
    # Pad videos to the same length.
    max_length = max([len(render) for render in renders])
    for i, render in enumerate(renders):
        assert render.dtype == np.uint8

        # Decrease brightness of the padded frames.
        final_frame = render[-1]
        final_image = Image.fromarray(final_frame)
        enhancer = ImageEnhance.Brightness(final_image)
        final_image = enhancer.enhance(0.5)
        final_frame = np.array(final_image)

        pad = np.repeat(final_frame[np.newaxis, ...], max_length - len(render), axis=0)
        renders[i] = np.concatenate([render, pad], axis=0)

        # Add borders.
        renders[i] = np.pad(renders[i], ((0, 0), (1, 1), (1, 1), (0, 0)), mode='constant', constant_values=0)
    renders = np.array(renders)  # (n, t, h, w, c)

    renders = reshape_video(renders, n_cols)  # (t, c, nr * h, nc * w)

    return wandb.Video(renders, fps=fps, format='mp4')


def get_latent_colors(latents, color_range=4):
    # normalize latents
    latents = latents / np.linalg.norm(latents, axis=-1, keepdims=True) * color_range

    num_latents, latent_dim = latents.shape[0], latents.shape[1]

    if latent_dim <= 2:
        # Use a predefined latent color scheme
        if latent_dim == 1:
            latents_2d = []
            d = 2.
            for i in range(len(latents)):
                latent = latents[i][0]
                if latent < 0:
                    abs_value = -latent
                    latents_2d.append((d - abs_value * d, d))
                else:
                    abs_value = latent
                    latents_2d.append((d, d - abs_value * d))
            latents = np.array(latents_2d)
        latents = np.array(latents)

        latent_colors = (latents - (-color_range)) / (color_range - (-color_range))
        latent_colors = np.hstack((
            latent_colors,
            (2 - np.sum(latent_colors, axis=1, keepdims=True)) / 2,
        ))
        latent_colors = np.clip(latent_colors, 0, 1)
        latent_colors = np.c_[latent_colors, np.full(len(latent_colors), 0.8)]
    else:
        if latent_dim > 3 and num_latents >= 3:
            pca = PCA(n_components=3)
            # Add random noises to break symmetry.
            pca_latents = np.vstack((latents, np.random.randn(latent_dim, latent_dim)))
            pca.fit(pca_latents)
            latent_colors = np.array(pca.transform(latents))
        elif latent_dim > 3 and num_latents < 3:
            latent_colors = latents[:, :3]
        elif latent_dim == 3:
            latent_colors = latents

        max_colors = np.array([color_range] * 3)
        min_colors = np.array([-color_range] * 3)
        if all((max_colors - min_colors) > 0):
            latent_colors = (latent_colors - min_colors) / (max_colors - min_colors)
        latent_colors = np.clip(latent_colors, 0, 1)

        latent_colors = np.c_[latent_colors, np.full(len(latent_colors), 0.8)]

    return latent_colors

def get_coverage_fig(trajs):
    traj_infos = defaultdict(list)
    for traj in trajs:
        first_latent = traj['latent'][0] if len(traj['latent']) > 0 else None
        traj_infos['latents'].append(first_latent)
        traj_infos['coords'].append(traj['coord'])

    traj_infos['coords'] = np.asarray(traj_infos['coords'])
    has_latents = all(latent is not None for latent in traj_infos['latents'])
    if has_latents:
        traj_infos['latents'] = np.asarray(traj_infos['latents'])
        latent_colors = get_latent_colors(traj_infos['latents'])
    else:
        latent_colors = np.tile(np.array([[0.25, 0.25, 0.25, 0.8]]), (len(trajs), 1))

    traj_coords = traj_infos['coords']
    coord_dim = traj_coords.shape[-1]
    assert coord_dim >= 2
    if coord_dim > 2:
        flatten_traj_coords = traj_coords.reshape([-1, coord_dim])
        pca = PCA(n_components=2)
        pca.fit(flatten_traj_coords)
        flatten_traj_coords = pca.transform(flatten_traj_coords)
        traj_coords = flatten_traj_coords.reshape([*traj_coords.shape[:-1], 2])

    fig, ax = plt.figure(dpi=300), plt.gca()
    square_axis_limit = 0.0
    for coords, color in zip(traj_coords, latent_colors):
        coords = np.array(coords)
        ax.plot(coords[:, 0], coords[:, 1], color=color, linewidth=0.7)

        max_coord, min_coord = np.max(np.abs(coords[:, :2])), np.min(np.abs(coords[:, :2]))
        square_axis_limit = max(square_axis_limit, max_coord + 0.1 * (max_coord - min_coord))
    square_axis_limit = square_axis_limit * 1.2

    ax.axis([-square_axis_limit, square_axis_limit, -square_axis_limit, square_axis_limit])
    ax.set_aspect('equal')
    if coord_dim == 2:
        ax.set_xlabel('x', fontsize=12)
        ax.set_ylabel('y', fontsize=12)
    else:
        ax.set_xlabel('PCA dim 0', fontsize=12)
        ax.set_ylabel('PCA dim 1', fontsize=12)

    return wandb.Image(fig, file_type='png')
