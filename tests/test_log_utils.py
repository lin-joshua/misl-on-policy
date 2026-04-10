from pathlib import Path
import tempfile
import types
import unittest
from unittest import mock

from utils.log_utils import WandbLogger


class WandbLoggerTest(unittest.TestCase):
    def test_init_matches_threaded_wandb_setup(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            run = types.SimpleNamespace(
                id='run123',
                name='demo-run',
                url='https://wandb.example/run123',
                finish=mock.Mock(),
            )
            settings_sentinel = object()
            fake_wandb = types.SimpleNamespace(
                init=mock.Mock(return_value=run),
                Settings=mock.Mock(return_value=settings_sentinel),
            )

            with mock.patch.dict('sys.modules', {'wandb': fake_wandb}):
                logger = WandbLogger(
                    enabled=True,
                    project='misl-working',
                    entity='alexa-princeton',
                    group='group',
                    name='name',
                    tags=['tag'],
                    mode='online',
                    run_dir=tmpdir,
                    config={'k': 'v'},
                )

            fake_wandb.Settings.assert_called_once_with(start_method='thread', _disable_stats=False)
            fake_wandb.init.assert_called_once_with(
                project='misl-working',
                entity='alexa-princeton',
                group='group',
                name='name',
                tags=['tag'],
                mode='online',
                dir=tmpdir,
                config={'k': 'v'},
                settings=settings_sentinel,
                save_code=True,
            )
            self.assertTrue((Path(tmpdir) / 'wandb_run.json').exists())
            logger.close()
            run.finish.assert_called_once_with()
