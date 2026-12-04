import io
import json
import os
import socket
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import yaml

import deploy
from bot.run_status import STATUS_LAUNCH_ID_ENV, read_status, write_status


MINIMAL = """\
onebot: {owner_qq: [23456789, 34567890], port: 0}
llm: {api_key: "key:#exact", base_url: "http://localhost:9000/v1", model: custom}
embedding: {enabled: true, provider: openai, model: custom-embedding}
vision: {enabled: true, mode: caption, model: custom-vision}
tts:
  provider: openai
  emotion_refs: {开心: {prompt_text: "hi # there"}}
chat: {typing_delay_min: 0, typing_delay_max: 0}
"""


class DeployTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        self.cfg = self.root / "config.yaml"
        self.override(deploy, "CONFIG_PATH", self.cfg)
        self.override(deploy, "RUN_STATUS_PATH", self.root / "data" / "run_status.json")

    def override(self, target, name, value):
        return self.enterContext(patch.object(target, name, value))

    def check_config(self, content=MINIMAL):
        self.cfg.write_text(content, encoding="utf-8")

    def test_configure_preserves_existing_typed_values(self):
        self.check_config()
        for action in ("ask", "ask_choice", "ask_yes_no"):
            self.override(deploy, action, Mock(side_effect=AssertionError("unexpected setup question")))
        deploy.configure()
        self.assertEqual(self.cfg.read_text(encoding="utf-8"), MINIMAL)
        self.assertFalse(self.cfg.with_suffix(".yaml.bak").exists())

    def test_tts_edit_is_incremental_and_preserves_backup(self):
        self.check_config()
        self.override(deploy, "ask_yes_no", lambda *a, **k: False)
        deploy.configure_tts_only()
        edited = yaml.safe_load(MINIMAL)
        edited["tts"]["enabled"] = False
        self.assertEqual(yaml.safe_load(self.cfg.read_bytes()), edited)
        self.assertEqual(self.cfg.with_suffix(".yaml.bak").read_text(encoding="utf-8"), MINIMAL)

    def test_invalid_candidate_does_not_replace_config_or_backup(self):
        for original in (MINIMAL, "llm: [unclosed"):
            with self.subTest(original=original):
                self.check_config(original)
                backup = self.cfg.with_suffix(".yaml.bak")
                backup.write_text("previous backup", encoding="utf-8")
                with self.assertRaises(deploy.DeployError):
                    deploy.write_config_yaml({("onebot", "owner_qq"): []})
                self.assertEqual(self.cfg.read_text(encoding="utf-8"), original)
                self.assertEqual(backup.read_text(encoding="utf-8"), "previous backup")

    def test_first_config_does_not_enable_addons(self):
        self.override(deploy, "ask", Mock(side_effect=["23456789", "first-key"]))
        self.override(deploy, "ask_yes_no", lambda *a, default: default)
        self.override(deploy, "ask_choice", Mock(side_effect=AssertionError("unexpected optional menu")))
        deploy.configure()
        data = yaml.safe_load(self.cfg.read_bytes())
        self.assertEqual(data["onebot"]["owner_qq"], [23456789])
        self.assertEqual(data["llm"]["api_key"], "first-key")
        for name in ("embedding", "vision", "stickers", "tts"):
            self.assertFalse(data.get(name, {}).get("enabled", False))
        self.assertFalse(data["proactive"]["greetings_enabled"])

    def test_setup_does_not_download_optional_model(self):
        for action in ("setup_venv", "install_llbot", "configure"):
            self.override(deploy, action, Mock())
        self.override(deploy, "doctor", Mock(return_value=0))
        self.override(deploy, "_in_project_venv", lambda: True)
        download = self.override(deploy, "download_embedding_model", Mock())
        self.assertEqual(deploy.setup(), 0)
        download.assert_not_called()

    def test_setup_uses_project_venv_after_installing_dependencies(self):
        prepare = self.override(deploy, "setup_venv", Mock())
        self.override(deploy, "_in_project_venv", lambda: False)

        def reexec(*args):
            prepare.assert_called_once()
            self.assertEqual(args, ("_finish_setup", "--no-llbot"))
            return 17

        self.override(deploy, "_run_in_venv", reexec)
        self.assertEqual(deploy.setup(no_llbot=True), 17)

    def test_launcher_waits_for_supervisor_cleanup_on_interrupt(self):
        supervisor = Mock()
        supervisor.wait.side_effect = [KeyboardInterrupt(), 0]
        self.override(deploy, "venv_python", lambda: Path(sys.executable))
        with patch.object(deploy.subprocess, "Popen", return_value=supervisor):
            self.assertEqual(deploy._run_in_venv("run"), 130)
        supervisor.terminate.assert_not_called()
        self.assertEqual(supervisor.wait.call_count, 2)

    def test_download_replaces_only_complete_file(self):
        class Response(io.BytesIO):
            headers = {"Content-Length": "8"}

        path = self.root / "asset.bin"
        path.write_bytes(b"old")
        with patch.object(deploy.urllib.request, "urlopen", return_value=Response(b"partial")):
            with self.assertRaises(deploy.DeployError):
                deploy.download("https://example.com/asset", path)
        self.assertEqual(path.read_bytes(), b"old")
        self.assertEqual(list(self.root.iterdir()), [path])
        with patch.object(deploy.urllib.request, "urlopen", return_value=Response(b"complete")):
            deploy.download("https://example.com/asset", path)
        self.assertEqual(path.read_bytes(), b"complete")
        self.assertEqual(list(self.root.iterdir()), [path])

    def test_interrupted_model_refresh_preserves_installed_file_set(self):
        model = self.root / "model"
        model.mkdir()
        (model / "first").write_bytes(b"old first")
        (model / "second").write_bytes(b"old second")
        self.override(deploy, "MODEL_DIR", model)
        self.override(deploy, "EMBEDDING_MODEL_FILES", ("first", "second"))

        def download(url, destination):
            if url.endswith("/second"):
                raise deploy.DeployError("failed")
            destination.write_bytes(b"new first")

        self.override(deploy, "download", download)
        with self.assertRaises(deploy.DeployError):
            deploy.download_embedding_model(force=True)
        self.assertEqual((model / "first").read_bytes(), b"old first")
        self.assertEqual((model / "second").read_bytes(), b"old second")
        self.assertEqual(list(self.root.iterdir()), [model])

    def test_tts_retry_does_not_skip_partial_weights(self):
        models = self.root / "tts_models"
        self.override(deploy, "TTS_MODELS_DIR", models)
        target = models / "fish_speech"
        (target / ".git").mkdir(parents=True)
        tts_python = target / ".venv" / deploy.VENV_PYTHON.relative_to(deploy.VENV_DIR)
        tts_python.parent.mkdir(parents=True)
        tts_python.touch()
        weights = target / deploy.LOCAL_TTS_SPECS["fish_speech"]["weights_subdir"]
        weights.mkdir(parents=True)
        (weights / "partial").write_bytes(b"unfinished")
        self.override(deploy.shutil, "which", lambda _: "git")
        self.override(deploy, "has_nvidia_gpu", lambda: (False, "no GPU"))
        calls = Mock(return_value=subprocess.CompletedProcess([], 3))

        def run(args, **kwargs):
            return calls(args, **kwargs) if "snapshot_download" in args[-1] else subprocess.CompletedProcess(args, 0)

        self.override(deploy.subprocess, "run", run)
        with self.assertRaisesRegex(deploy.DeployError, "下载"):
            deploy.install_local_tts("fish_speech")
        self.assertEqual((weights / "partial").read_bytes(), b"unfinished")
        calls.assert_called_once()

    @unittest.skipUnless(os.name == "nt", "bundled LLBot installer is Windows-only")
    def test_invalid_llbot_package_preserves_install(self):
        installed = self.root / "llbot"
        installed.mkdir()
        executable = installed / "LuckyLillia.exe"
        executable.write_bytes(b"existing")
        self.override(deploy, "LLBOT_DIR", installed)
        self.override(deploy, "LLBOT_EXE", executable)
        self.override(deploy, "download", lambda url, p: p.write_bytes(b"invalid archive"))
        with self.assertRaisesRegex(deploy.DeployError, "压缩包"):
            deploy.install_llbot(force=True)
        self.assertEqual(executable.read_bytes(), b"existing")
        self.assertEqual(list(self.root.iterdir()), [installed])

    def test_doctor_reports_required_failure(self):
        self.override(deploy, "VENV_PYTHON", self.root / "missing-python")
        self.assertEqual(deploy.doctor(no_llbot=True), 1)

    def test_doctor_model_network_probe_is_opt_in(self):
        self.check_config()
        self.override(deploy, "VENV_PYTHON", self.cfg)
        self.override(deploy.subprocess, "run", lambda *a, **k: subprocess.CompletedProcess([], 0, "", ""))
        probe = self.override(deploy, "_probe_llm", Mock(return_value=(False, "HTTP 401")))
        self.assertEqual(deploy.doctor(no_llbot=True), 0)
        probe.assert_not_called()
        self.assertEqual(deploy.doctor(no_llbot=True, probe_model=True), 1)
        probe.assert_called_once()

    def test_cleanup_after_bot_spawn_fails(self):
        llbot = Mock()
        llbot.poll.return_value = None
        self.override(deploy, "start_llbot", lambda: llbot)
        self.override(deploy, "start_tts", lambda: None)
        self.override(deploy, "start_bot", Mock(side_effect=deploy.DeployError("failed to start")))
        with self.assertRaisesRegex(deploy.DeployError, "failed to start"):
            deploy.run_both()
        llbot.terminate.assert_called_once()
        llbot.wait.assert_called_once()

    def test_tts_failure_does_not_prevent_bot_start(self):
        self.override(deploy, "start_llbot", lambda: None)
        self.override(deploy, "start_tts", Mock(side_effect=OSError("bad optional command")))
        bot = self.override(deploy, "start_bot", Mock(return_value=None))
        deploy.run_both()
        bot.assert_called_once()

    @unittest.skipUnless(os.name == "nt", "Windows CreateProcess does not search the child cwd")
    def test_windows_tts_launch_resolves_executable_relative_to_cwd(self):
        cwd = self.root / "voice project"
        cwd.mkdir()
        exe = cwd / "voice.exe"
        exe.touch()
        self.check_config(MINIMAL.replace(
            "  provider: openai",
            '  provider: openai\n  enabled: true\n  launch_cwd: voice project\n  launch_cmd: \'voice.exe --arg "two words"\'',
        ))
        self.override(deploy, "is_port_listening", lambda *a: False)
        spawn = self.override(deploy, "_spawn", Mock())
        deploy.start_tts()
        spawn.assert_called_once_with('voice.exe --arg "two words"', cwd=cwd, executable=exe)

    def test_unrelated_listener_is_real_bot_port_conflict(self):
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            port = sock.getsockname()[1]
            self.check_config(MINIMAL.replace("port: 0", f"port: {port}"))
            with self.assertRaisesRegex(deploy.DeployError, str(port)):
                deploy.start_bot()

    def test_status_reader_rejects_stale_pid_and_unbound_port(self):
        path = deploy.RUN_STATUS_PATH
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            host, port = sock.getsockname()
            write_status(path, host=host, port=port, onebot_connected=False)
            state = read_status(path, expected_pid=os.getpid(), expected_port=0)
            self.assertIsNotNone(state)
            self.assertEqual(state.port, port)
            self.assertIs(state.onebot_connected, False)
            self.assertIsNone(read_status(path, expected_pid=os.getpid() + 1))
            self.assertIsNone(read_status(path, expected_port=port % 65535 + 1))
            raw = json.loads(path.read_text(encoding="utf-8"))
            raw["pid"] = 2**31 - 1
            path.write_text(json.dumps(raw), encoding="utf-8")
            self.assertIsNone(read_status(path))
            write_status(path, host=host, port=port, onebot_connected=True)
        self.assertIsNone(read_status(path))

    def test_status_correlates_windows_venv_launcher_with_child(self):
        path = deploy.RUN_STATUS_PATH
        with patch.dict(os.environ, {STATUS_LAUNCH_ID_ENV: "this-launch"}), socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            sock.listen()
            host, port = sock.getsockname()
            write_status(path, host=host, port=port, onebot_connected=False)
            self.assertIsNone(read_status(path, expected_launch_id="last-launch"))
            self.assertIsNotNone(read_status(path, expected_launch_id="this-launch"))

    @unittest.skipUnless(os.name == "nt" or Path("/proc/self/stat").is_file(), "listener ownership requires Windows or procfs")
    def test_status_rejects_live_pid_if_port_belongs_to_another_process(self):
        process = subprocess.Popen(
            [sys.executable, "-c", (
                "import socket, sys; s = socket.socket(); s.bind(('127.0.0.1', 0)); "
                "s.listen(); print(s.getsockname()[1], flush=True); sys.stdin.read()"
            )],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
        )
        try:
            port = int(process.stdout.readline())
            write_status(deploy.RUN_STATUS_PATH, host="127.0.0.1", port=port, onebot_connected=False)
            self.assertIsNone(read_status(deploy.RUN_STATUS_PATH))
        finally:
            process.communicate(timeout=10)

    @unittest.skipUnless(os.name == "nt", "Windows PowerShell integration")
    def test_powershell_stops_on_setup_failure(self):
        (self.root / "deploy.py").write_text("raise SystemExit(17)\n", encoding="utf-8")
        script = deploy.ROOT / "install.ps1"
        env = {k: v for k, v in os.environ.items() if k.upper() != "PATH"}
        env.update(PENGUIN_BOT_DIR=str(self.root), PATH=f"{Path(sys.executable).parent};{os.environ['PATH']}")
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-File", str(script)],
            env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"deploy.py setup failed (exit code 17)", result.stderr)

    def test_start_llbot_ensures_plugin_temp_dir(self):
        llbot_dir = self.root / "llbot"
        llbot_data = llbot_dir / "bin" / "llbot" / "data"
        llbot_data.mkdir(parents=True)
        self.override(deploy, "LLBOT_DIR", llbot_dir)
        self.override(deploy, "is_port_listening", lambda *a: True)
        self.override(deploy, "_llbot_webui_responds", lambda: True)
        deploy.start_llbot()
        self.assertTrue((llbot_data / "plugin-data" / "@luckylillia-dev+plugin-nt-protocol" / "temp").is_dir())
