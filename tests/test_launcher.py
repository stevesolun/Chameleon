"""Startup must not advertise a usable URL until the actual server is ready."""

from contextlib import redirect_stdout, redirect_stderr
import importlib.util
import io
from pathlib import Path
import subprocess
import unittest
from unittest.mock import Mock, patch


spec = importlib.util.spec_from_file_location("chameleon_checkout_start", Path(__file__).parents[1] / "start.py")
launcher = importlib.util.module_from_spec(spec)
spec.loader.exec_module(launcher)


class LauncherTests(unittest.TestCase):
    def test_missing_docker_is_diagnostic_not_a_fake_ready_url(self):
        output = io.StringIO()
        with patch.object(launcher, "docker_status", return_value=(False, "Docker engine is unavailable.")), \
                patch.object(launcher, "port_available", return_value=True), \
                patch.object(launcher.webbrowser, "open") as browser, \
                redirect_stderr(output):
            self.assertEqual(launcher.main(["--mode", "docker"]), 1)
        browser.assert_not_called()
        self.assertIn("Docker engine is unavailable", output.getvalue())
        self.assertNotIn("is ready:", output.getvalue())

    def test_occupied_port_does_not_launch_or_open_another_app(self):
        with patch.object(launcher, "port_available", return_value=False), \
                patch.object(launcher.subprocess, "Popen") as process, \
                patch.object(launcher.webbrowser, "open") as browser, \
                redirect_stderr(io.StringIO()):
            self.assertEqual(launcher.main(["--mode", "python"]), 1)
        process.assert_not_called()
        browser.assert_not_called()

    def test_install_failure_keeps_browser_closed(self):
        with patch.object(launcher, "port_available", return_value=True), \
                patch.object(launcher, "prepare_python", side_effect=subprocess.CalledProcessError(1, "pip")), \
                patch.object(launcher.webbrowser, "open") as browser, \
                redirect_stderr(io.StringIO()):
            self.assertEqual(launcher.main(["--mode", "python"]), 1)
        browser.assert_not_called()

    def test_browser_opens_only_after_health_success(self):
        events = []
        process = Mock()
        process.wait.return_value = 0
        process.poll.return_value = 0
        with patch.object(launcher, "port_available", return_value=True), \
                patch.object(launcher, "prepare_python", return_value=Path("python")), \
                patch.object(launcher.subprocess, "Popen", return_value=process), \
                patch.object(launcher, "wait_until_ready", side_effect=lambda *_: events.append("ready")), \
                patch.object(launcher.webbrowser, "open", side_effect=lambda _: events.append("browser")), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(launcher.main(["--mode", "python"]), 0)
        self.assertEqual(events, ["ready", "browser"])

    def test_crashed_server_never_passes_health_check(self):
        process = Mock(returncode=2)
        process.poll.return_value = 2
        with self.assertRaisesRegex(RuntimeError, "stopped before becoming ready"):
            launcher.wait_until_ready(process, 8501)

    def test_check_has_no_install_or_start_side_effects(self):
        with patch.object(launcher, "port_available", return_value=True), \
                patch.object(launcher, "python_ready", return_value=True), \
                patch.object(launcher, "prepare_python") as install, \
                patch.object(launcher.subprocess, "Popen") as process, \
                redirect_stdout(io.StringIO()):
            self.assertEqual(launcher.main(["--mode", "python", "--check"]), 0)
        install.assert_not_called()
        process.assert_not_called()

    def test_detached_docker_stays_running_after_verified_startup(self):
        with patch.object(launcher, "docker_status", return_value=(True, "ready")), \
                patch.object(launcher, "port_available", return_value=True), \
                patch.object(launcher.subprocess, "run") as run, \
                patch.object(launcher, "wait_until_ready") as ready, \
                patch.object(launcher.webbrowser, "open"), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(launcher.main(["--mode", "docker", "--detach", "--startup-timeout", "120"]), 0)
        ready.assert_called_once_with(None, 8501, 120)
        self.assertEqual(run.call_count, 1)
        self.assertIn("--detach", run.call_args.args[0])

    def test_detached_startup_failure_stops_the_container(self):
        with patch.object(launcher, "docker_status", return_value=(True, "ready")), \
                patch.object(launcher, "port_available", return_value=True), \
                patch.object(launcher.subprocess, "run") as run, \
                patch.object(launcher, "wait_until_ready", side_effect=RuntimeError("not healthy")), \
                patch.object(launcher.webbrowser, "open") as browser, \
                redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            self.assertEqual(launcher.main(["--mode", "docker", "--detach"]), 1)
        browser.assert_not_called()
        self.assertEqual(run.call_args.args[0], ["docker", "compose", "stop", "chameleon"])

    def test_python_detach_is_rejected_before_installation(self):
        with patch.object(launcher, "port_available", return_value=True), \
                patch.object(launcher, "prepare_python") as install, \
                redirect_stderr(io.StringIO()):
            self.assertEqual(launcher.main(["--mode", "python", "--detach"]), 1)
        install.assert_not_called()


if __name__ == "__main__":
    unittest.main()
