"""Exercise the real shell/Make entry points with isolated local stubs.

These tests never install packages, contact a network, or call a model. Both
privileged and unprivileged execution use the fake apt-get/sudo below.
"""

import json
import os
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest


REPOSITORY = Path(__file__).resolve().parents[1]
PACKAGES = ["python3", "python3-venv", "python3-pip", "ca-certificates", "libsndfile1"]


@unittest.skipUnless(os.name == "posix" and shutil.which("bash") and shutil.which("make"), "Requires POSIX bash and make")
class BootstrapTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory(prefix="audiotrust-bootstrap-test-")
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        for name in ("Makefile", "init.sh", ".env.example"):
            shutil.copy2(REPOSITORY / name, self.root / name)
        (self.root / "requirements.txt").write_text("# Intentionally empty test fixture.\n")
        (self.root / "experiment.json").write_text("{}\n")
        self.bin = self.root / "fakebin"
        self.bin.mkdir()
        self.log = self.root / "calls.jsonl"
        self.environment = {
            **os.environ,
            "PATH": str(self.bin) + os.pathsep + os.environ.get("PATH", ""),
            "BOOTSTRAP_TEST_LOG": str(self.log),
            "BOOTSTRAP_TEST_MISSING_PACKAGES": "0",
            "BOOTSTRAP_TEST_FAIL_RUN": "0",
        }
        # A parent make invocation can export a jobserver or dry-run flag. The
        # child make in this test must execute its own isolated stub recipes.
        for key in ("MAKEFLAGS", "MFLAGS", "MAKELEVEL"):
            self.environment.pop(key, None)
        self._script("dpkg-query", """
import os, sys
if os.environ['BOOTSTRAP_TEST_MISSING_PACKAGES'] == '1':
    sys.exit(1)
print('install ok installed', end='')
""")
        self._script("apt-get", """
import json, os, sys
with open(os.environ['BOOTSTRAP_TEST_LOG'], 'a') as log:
    log.write(json.dumps({'program': 'apt-get', 'args': sys.argv[1:]}) + '\\n')
if sys.argv[1] not in ('update', 'install'):
    sys.exit(99)
""")
        # This wrapper cannot invoke the real sudo; its commands resolve through
        # the fake PATH, including apt-get following an `env ...` invocation.
        sudo = self.bin / "sudo"
        sudo.write_text('#!/bin/sh\nexec "$@"\n')
        sudo.chmod(0o755)
        self.python = self._script("fake-python", """
import json, os, pathlib, sys
args = sys.argv[1:]
def record(phase):
    with open(os.environ['BOOTSTRAP_TEST_LOG'], 'a') as log:
        log.write(json.dumps({'program': 'python', 'phase': phase, 'args': args}) + '\\n')
record('start')
if args[:2] == ['-m', 'venv']:
    target = pathlib.Path(args[2]) / 'bin' / 'python'
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(pathlib.Path(__file__).read_text())
    target.chmod(0o755)
elif args[:3] == ['-m', 'pip', 'install']:
    pass
elif args and args[0] == '-c':
    pass
elif args[:2] == ['-m', 'audiotrust_lab']:
    if args[2] not in ('init', 'run', 'report', 'verify'):
        sys.exit(99)
    if args[2] == 'run' and os.environ['BOOTSTRAP_TEST_FAIL_RUN'] == '1':
        sys.exit(7)
else:
    sys.exit(99)
record('end')
""")

    def _script(self, name, body):
        path = self.bin / name
        path.write_text(f"#!{sys.executable}\n" + body.lstrip(), encoding="utf-8")
        path.chmod(0o755)
        return path

    def _make(self, *arguments, success=True):
        process = subprocess.run(
            ["make", "--no-print-directory", *arguments],
            cwd=self.root, env=self.environment,
            text=True, capture_output=True, timeout=20,
        )
        if success:
            self.assertEqual(process.returncode, 0, process.stdout + process.stderr)
        else:
            self.assertNotEqual(process.returncode, 0, process.stdout + process.stderr)
        return process

    def _calls(self):
        if not self.log.exists():
            return []
        return [json.loads(line) for line in self.log.read_text().splitlines()]

    def _cli_calls(self):
        return [call for call in self._calls() if call["program"] == "python" and call["args"][:2] == ["-m", "audiotrust_lab"]]

    def _prepared_environment(self):
        target = self.root / ".venv" / "bin" / "python"
        target.parent.mkdir(parents=True)
        shutil.copy2(self.python, target)

    def test_fresh_init_installs_missing_packages_and_prepares_data_only(self):
        self.environment["BOOTSTRAP_TEST_MISSING_PACKAGES"] = "1"
        self._make("init", f"BASE_PYTHON={self.python}")
        os_calls = [call["args"] for call in self._calls() if call["program"] == "apt-get"]
        self.assertEqual(os_calls, [["update"], ["install", "--yes", "--no-install-recommends", *PACKAGES]])
        venv_calls = [call for call in self._calls() if call.get("phase") == "start" and call["args"][:2] == ["-m", "venv"]]
        self.assertEqual(len(venv_calls), 1)
        self.assertTrue((self.root / ".venv/bin/python").is_file())
        self.assertTrue((self.root / ".env").is_file())
        cli = [call for call in self._cli_calls() if call["phase"] == "start"]
        self.assertEqual([call["args"][2] for call in cli], ["init"])

    def test_repeated_init_preserves_credentials_and_reuses_venv(self):
        args = ("init", f"BASE_PYTHON={self.python}", "ENV_FILE=private/credentials.env")
        self._make(*args)
        credentials = self.root / "private/credentials.env"
        expected = "DASHSCOPE_API_KEY=fixture-only-not-a-real-key\n"
        credentials.write_text(expected)
        self._make(*args)
        self.assertEqual(credentials.read_text(), expected)
        self.assertEqual(stat.S_IMODE(credentials.stat().st_mode), 0o600)
        calls = self._calls()
        self.assertFalse(any(call["program"] == "apt-get" for call in calls))
        starts = [call["args"] for call in calls if call.get("phase") == "start"]
        self.assertEqual(sum(args[:2] == ["-m", "venv"] for args in starts), 1)
        self.assertEqual(sum(args[:3] == ["-m", "audiotrust_lab", "init"] for args in starts), 2)
        self.assertNotIn("fixture-only-not-a-real-key", self.log.read_text())

    def test_default_parallel_make_runs_three_repeats_before_report(self):
        self._prepared_environment()
        self._make("-j8")
        calls = self._cli_calls()
        self.assertEqual([(call["args"][2], call["phase"]) for call in calls], [
            ("run", "start"), ("run", "end"), ("report", "start"), ("report", "end"),
        ])
        run_args = calls[0]["args"]
        self.assertEqual(run_args[run_args.index("--repeats") + 1], "3")
        self.assertNotIn("--repeats", calls[2]["args"])

    def test_make_overrides_reach_the_correct_commands(self):
        self._prepared_environment()
        self._make(
            "run", "verify", "report", "N=5", "INFER_MODELS=audio-a,audio-b",
            "EVAL_MODELS=judge-a", "RETRY_FAILED=1", "RETRY_UNKNOWN=1",
            "OFFLINE=1", "CONFIG=alternative.json", "ENV_FILE=private.env", "PLAN=prior-plan",
        )
        calls = {call["args"][2]: call["args"] for call in self._cli_calls() if call["phase"] == "start"}
        self.assertEqual(set(calls), {"run", "report", "verify"})
        run_args = calls["run"]
        self.assertEqual(run_args[run_args.index("--repeats") + 1], "5")
        self.assertIn("--retry-failed", run_args)
        self.assertIn("--retry-unknown", run_args)
        for name in ("run", "verify"):
            self.assertEqual(calls[name][calls[name].index("--inference") + 1], "audio-a,audio-b")
            self.assertEqual(calls[name][calls[name].index("--evaluators") + 1], "judge-a")
        self.assertIn("--offline", calls["verify"])
        self.assertNotIn("--retry-failed", calls["verify"])
        self.assertNotIn("--inference", calls["report"])
        self.assertEqual(calls["report"][calls["report"].index("--plan") + 1], "prior-plan")
        for args in calls.values():
            self.assertEqual(args[args.index("--config") + 1], "alternative.json")
            self.assertEqual(args[args.index("--env-file") + 1], "private.env")

    def test_report_is_independent_of_run_and_verify(self):
        self._prepared_environment()
        self._make("report")
        self.assertEqual([call["args"][2] for call in self._cli_calls() if call["phase"] == "start"], ["report"])

    def test_failed_run_stops_default_make_before_report(self):
        self._prepared_environment()
        self.environment["BOOTSTRAP_TEST_FAIL_RUN"] = "1"
        self._make("-j8", success=False)
        self.assertEqual([call["args"][2] for call in self._cli_calls()], ["run"])

    def test_missing_environment_points_to_init_without_other_actions(self):
        process = self._make("run", success=False)
        self.assertIn("make init", process.stderr)
        self.assertEqual(self._calls(), [])


if __name__ == "__main__":
    unittest.main()
