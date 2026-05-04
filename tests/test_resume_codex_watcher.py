import os
from pathlib import Path
import subprocess
import tempfile
import unittest


REPO_ROOT = Path(__file__).resolve().parents[1]
WATCHER = REPO_ROOT / 'scripts' / 'resume_codex_on_state_change.sh'


class ResumeCodexWatcherTest(unittest.TestCase):
    def test_completion_only_resumes_with_success_prompt(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            fake_bin = tmp / 'bin'
            fake_bin.mkdir()
            state_file = tmp / 'sacct_state'
            exit_file = tmp / 'sacct_exit'
            codex_log = tmp / 'codex_args.log'
            state_dir = tmp / 'watch_state'

            (fake_bin / 'sacct').write_text(
                '#!/usr/bin/env bash\n'
                'printf "123|%s|%s\\n" "$(cat "$FAKE_SACCT_STATE")" "$(cat "$FAKE_SACCT_EXIT")"\n'
            )
            (fake_bin / 'codex').write_text(
                '#!/usr/bin/env bash\n'
                'printf "%s\\n" "$*" >> "$FAKE_CODEX_LOG"\n'
            )
            os.chmod(fake_bin / 'sacct', 0o755)
            os.chmod(fake_bin / 'codex', 0o755)

            env = os.environ.copy()
            env['PATH'] = f'{fake_bin}:{env["PATH"]}'
            env['FAKE_SACCT_STATE'] = str(state_file)
            env['FAKE_SACCT_EXIT'] = str(exit_file)
            env['FAKE_CODEX_LOG'] = str(codex_log)

            command = [
                'bash',
                str(WATCHER),
                '--session-id',
                'test-session',
                '--job-id',
                '123',
                '--resume-on-completion',
                '--min-interval-seconds',
                '999999',
                '--state-dir',
                str(state_dir),
                '--repo-dir',
                str(REPO_ROOT),
            ]

            state_file.write_text('PENDING')
            exit_file.write_text('-')
            first = subprocess.run(command, check=True, capture_output=True, text=True, env=env)
            self.assertIn('status=initialized baseline recorded', first.stdout)
            self.assertFalse(codex_log.exists())

            state_file.write_text('RUNNING')
            second = subprocess.run(command, check=True, capture_output=True, text=True, env=env)
            self.assertIn('status=change_detected_no_job_completion', second.stdout)
            self.assertFalse(codex_log.exists())

            state_file.write_text('COMPLETED')
            exit_file.write_text('0:0')
            third = subprocess.run(command, check=True, capture_output=True, text=True, env=env)
            self.assertIn('status=job_completion_detected', third.stdout)
            self.assertIn('resume=completed', third.stdout)
            self.assertIn(
                '/goal resume SLURM job(s) completed successfully: 123.',
                codex_log.read_text(),
            )


if __name__ == '__main__':
    unittest.main()
