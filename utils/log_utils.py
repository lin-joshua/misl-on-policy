import csv
import json
from pathlib import Path


class CsvLogger:
    """Append metric rows with a header fixed on the first write."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.header = None
        self.file = None
        self.writer = None

    def log(self, row, step):
        row = dict(row)
        row['step'] = step
        if self.file is None:
            self.file = self.path.open('w', newline='')
            self.header = list(row.keys())
            self.writer = csv.DictWriter(self.file, fieldnames=self.header, extrasaction='ignore')
            self.writer.writeheader()
        self.writer.writerow({key: row.get(key, '') for key in self.header})
        self.file.flush()

    def close(self):
        if self.file is not None:
            self.file.close()

    def log_image(self, key, path, step):
        del key, path, step


class CompositeLogger:
    """Log metrics to multiple backends."""

    def __init__(self, *loggers):
        self.loggers = [logger for logger in loggers if logger is not None]

    def log(self, row, step):
        for logger in self.loggers:
            logger.log(row, step=step)

    def close(self):
        for logger in self.loggers:
            logger.close()

    def log_image(self, key, path, step):
        for logger in self.loggers:
            log_image = getattr(logger, 'log_image', None)
            if callable(log_image):
                log_image(key, path, step=step)


class WandbLogger:
    """Optional `wandb` logger with the same interface as `CsvLogger`."""

    def __init__(
        self,
        *,
        enabled,
        project,
        entity,
        group,
        name,
        tags,
        mode,
        run_dir,
        config,
    ):
        self.run = None
        if not enabled:
            return

        if not project:
            raise ValueError('`wandb` logging requires `wandb_project`.')

        import wandb

        run_dir = Path(run_dir)
        run_dir.mkdir(parents=True, exist_ok=True)
        self.run = wandb.init(
            project=project,
            entity=entity,
            group=group,
            name=name,
            tags=tags,
            mode=mode,
            dir=str(run_dir),
            config=config,
            settings=wandb.Settings(
                start_method='thread',
                _disable_stats=False,
            ),
            save_code=True,
        )
        metadata = {
            'project': project,
            'entity': entity,
            'group': group,
            'name': name,
            'tags': tags,
            'mode': mode,
            'run_id': getattr(self.run, 'id', None),
            'run_name': getattr(self.run, 'name', name),
            'run_url': None if mode == 'offline' else getattr(self.run, 'url', None),
        }
        (run_dir / 'wandb_run.json').write_text(json.dumps(metadata, indent=2))

    def log(self, row, step):
        if self.run is not None:
            self.run.log(dict(row), step=step)

    def log_image(self, key, path, step):
        if self.run is not None:
            import wandb

            self.run.log({key: wandb.Image(str(path))}, step=step)

    def close(self):
        if self.run is not None:
            self.run.finish()
            self.run = None
