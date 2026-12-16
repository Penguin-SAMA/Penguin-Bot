import io
import json
import os
import socket
import subprocess
import sys
import unittest
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import yaml

import deploy
from bot.run_status import STATUS_LAUNCH_ID_ENV, read_status, write_status
from bot.updater import UpdateResult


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
        # 测试默认不访问网络：更新检查按“已是最新”返回。
        self.override(deploy, "check_and_update", Mock(return_value=UpdateResult("up-to-date", "已是最新版本（test）")))

    def override(self, target, name, value):
        return self.enterContext(patch.object(target, name, value))

    def check_config(self, content=MINIMAL):
        self.cfg.write_text(content, encoding="utf-8")

    def answer_defaults(self, asked=None):
        """每个问题都直接回车：返回默认值，模拟用户一路按回车。"""

        def ask_default(prompt, default="", **kwargs):
            if asked is not None:
                asked.append(prompt)
            return default or "test-key"

        def choose_default(prompt, options, default_index=0, **kwargs):
            if asked is not None:
                asked.append(prompt)
            return options[default_index][0]

        def yes_default(prompt, default=True, **kwargs):
            if asked is not None:
                asked.append(prompt)
            return default

        self.override(deploy, "ask", ask_default)
        self.override(deploy, "ask_choice", choose_default)
        self.override(deploy, "ask_yes_no", yes_default)

    def test_configure_asks_only_basic_questions_and_rerun_keeps_answers(self):
        self.check_config()
        asked: list[str] = []
        self.answer_defaults(asked)
        deploy.configure()
        self.assertLessEqual(len(asked), 12, f"问题过多：{asked}")
        for keyword in ("语义向量检索", "识图", "语音"):
            self.assertTrue(any(keyword in prompt for prompt in asked), f"没有询问：{keyword}")
        for keyword in ("温度", "Token", "端口", "知识库", "表情包", "主动", "成长", "人设包", "高级参数"):
            self.assertFalse(any(keyword in prompt for prompt in asked), f"不应该询问：{keyword}")
        first = self.cfg.read_text(encoding="utf-8")
        deploy.configure()  # 再用当前配置一路回车，不应产生改动
        self.assertEqual(self.cfg.read_text(encoding="utf-8"), first)

    def test_generated_config_keeps_full_comments(self):
        def ask_value(prompt, default="", **kwargs):
            return "23456789" if "QQ" in prompt else (default or "test-key")

        self.override(deploy, "ask", ask_value)
        self.override(deploy, "ask_yes_no", lambda *args, **kwargs: False)
        self.override(deploy, "ask_choice", lambda prompt, options, default_index=0, **kwargs: options[default_index][0])
        deploy.configure()
        text = self.cfg.read_text(encoding="utf-8")
        for marker in ("# 白名单 QQ 号", "# 语音服务协议", "# 免打扰开始", "# 前缀缓存友好布局"):
            self.assertIn(marker, text)
        self.assertGreater(text.count("#"), 100)
        deploy._load_runtime_config()  # 生成的配置必须能通过运行时校验
        first = self.cfg.read_bytes()
        deploy.configure()  # 再次全回车不应改变文件
        self.assertEqual(self.cfg.read_bytes(), first)

    def test_example_template_renders_every_field(self):
        example = (deploy.ROOT / "config.example.yaml").read_text(encoding="utf-8")
        data = yaml.safe_load(example)
        rendered = deploy.render_commented_config(example, data)
        self.assertIsNotNone(rendered)
        self.assertEqual(yaml.safe_load(rendered), data)

    def test_render_returns_none_when_template_is_incomplete(self):
        self.assertIsNone(deploy.render_commented_config("section:\n  known: 1\n", {"section": {"known": 1, "extra": 2}}))

    def test_features_command_upgrades_old_config_and_honours_answers(self):
        self.check_config()
        self.override(deploy, "ask_yes_no", lambda prompt, default=True, **kwargs: True)
        deploy.configure_features()
        data = yaml.safe_load(self.cfg.read_bytes())
        self.assertTrue(data["life"]["enabled"])
        self.assertTrue(data["personality"]["enabled"])
        text = self.cfg.read_text(encoding="utf-8")
        self.assertIn("# 拟人化生活模拟", text)
        self.assertIn("# 人格属性", text)
        deploy._load_runtime_config()

        self.override(deploy, "ask_yes_no", lambda prompt, default=True, **kwargs: False)
        deploy.configure_features()
        data = yaml.safe_load(self.cfg.read_bytes())
        self.assertFalse(data["life"]["enabled"])
        self.assertFalse(data["personality"]["enabled"])
        self.assertIn("# 拟人化生活模拟", self.cfg.read_text(encoding="utf-8"))

    def test_tts_edit_is_incremental_and_preserves_backup(self):
        self.check_config()
        self.override(deploy, "ask_yes_no", lambda *a, **k: False)
        deploy.configure_tts_only()
        data = yaml.safe_load(self.cfg.read_bytes())
        self.assertFalse(data["tts"]["enabled"])
        self.assertEqual(data["onebot"]["owner_qq"], [23456789, 34567890])
        self.assertEqual(data["llm"]["api_key"], "key:#exact")
        # 写入时会保留带注释的完整模板
        text = self.cfg.read_text(encoding="utf-8")
        self.assertIn("# 监听地址", text)
        self.assertGreater(text.count("#"), 50)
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

    def test_first_config_asks_optional_features_and_honours_answers(self):
        asked: list[str] = []

        def ask_value(prompt, default="", **kwargs):
            asked.append(prompt)
            return "23456789" if "QQ" in prompt else (default or "test-key")

        self.override(deploy, "ask", ask_value)
        self.override(deploy, "ask_yes_no", lambda prompt, default=True, **kwargs: False)
        self.override(deploy, "ask_choice", lambda prompt, options, default_index=0, **kwargs: options[default_index][0])
        deploy.configure()
        data = yaml.safe_load(self.cfg.read_bytes())
        self.assertEqual(data["onebot"]["owner_qq"], [23456789])
        self.assertEqual(data["llm"]["api_key"], "test-key")
        for name in ("embedding", "vision", "tts"):
            self.assertFalse(data[name]["enabled"], name)
        # 未在 setup 里询问的功能沿用 config.example.yaml 的默认值
        for name in ("knowledge", "emotion", "stickers", "proactive", "growth"):
            self.assertTrue(data[name]["enabled"], name)
        for keyword in ("知识库", "表情包", "主动", "成长"):
            self.assertFalse(any(keyword in prompt for prompt in asked), f"不应该询问：{keyword}")

    def test_voice_answer_enters_full_tts_wizard(self):
        def ask_value(prompt, default="", **kwargs):
            return "23456789" if "QQ" in prompt else (default or "test-key")

        def fake_collect(existing, values, **kwargs):
            values[("tts", "provider")] = "deepseek"
            values[("tts", "base_url")] = "https://api.deepseek.com"
            values[("tts", "api_key")] = ""
            values[("tts", "voice")] = "stella"
            values[("tts", "media_type")] = "wav"
            values[("tts", "launch_cmd")] = ""
            values[("tts", "launch_cwd")] = ""

        self.override(deploy, "ask", ask_value)
        self.override(deploy, "ask_yes_no", lambda prompt, default=True, **kwargs: "语音" in prompt)
        self.override(deploy, "ask_choice", lambda prompt, options, default_index=0, **kwargs: options[default_index][0])
        collect = Mock(side_effect=fake_collect)
        self.override(deploy, "_collect_tts_config", collect)
        deploy.configure()
        collect.assert_called_once()
        data = yaml.safe_load(self.cfg.read_bytes())
        self.assertTrue(data["tts"]["enabled"])
        self.assertEqual(data["tts"]["provider"], "deepseek")

    def test_vision_caption_asks_for_vision_model(self):
        asked: list[str] = []

        def ask_value(prompt, default="", **kwargs):
            asked.append(prompt)
            return "23456789" if "QQ" in prompt else (default or "test-key")

        def choose_caption(prompt, options, default_index=0, **kwargs):
            asked.append(prompt)
            return "caption" if prompt.startswith("识图方式") else options[default_index][0]

        self.override(deploy, "ask", ask_value)
        self.override(deploy, "ask_yes_no", lambda prompt, default=True, **kwargs: "图片" in prompt)
        self.override(deploy, "ask_choice", choose_caption)
        deploy.configure()
        self.assertTrue(any("视觉模型名称" in prompt for prompt in asked))
        data = yaml.safe_load(self.cfg.read_bytes())
        self.assertTrue(data["vision"]["enabled"])
        self.assertEqual(data["vision"]["mode"], "caption")

    def test_setup_does_not_download_optional_model(self):
        for action in ("setup_venv", "install_llbot", "configure"):
            self.override(deploy, action, Mock())
        self.override(deploy, "doctor", Mock(return_value=0))
        self.override(deploy, "ask_yes_no", lambda *args, **kwargs: False)
        self.override(deploy, "_in_project_venv", lambda: True)
        download = self.override(deploy, "download_embedding_model", Mock())
        self.assertEqual(deploy.setup(), 0)
        download.assert_not_called()

    def test_manual_update_syncs_defaults_only_after_success(self):
        sync = self.override(deploy, "_sync_installed_defaults", Mock())
        for status in ("updated", "recovered", "up-to-date", "skipped", "error"):
            with self.subTest(status=status), patch.object(deploy, "maybe_update", return_value=status):
                sync.reset_mock()
                deploy._dispatch("update")
                self.assertEqual(sync.called, status in {"updated", "recovered", "up-to-date"})

    def test_maybe_update_reports_and_installs_requirements(self):
        result = UpdateResult("updated", "已更新 aaaaaaaa → bbbbbbbb", "a" * 40, "b" * 40, requirements_changed=True)
        self.override(deploy, "check_and_update", Mock(return_value=result))
        install = self.override(deploy, "install_requirements", Mock(return_value=(True, "")))
        deploy.maybe_update()
        install.assert_called_once()

    def test_maybe_update_does_not_install_when_up_to_date(self):
        result = UpdateResult("up-to-date", "已是最新版本（aaaaaaaa）")
        self.override(deploy, "check_and_update", Mock(return_value=result))
        install = self.override(deploy, "install_requirements", Mock())
        deploy.maybe_update()
        install.assert_not_called()

    def test_maybe_update_never_raises_on_failure(self):
        self.override(deploy, "check_and_update", Mock(return_value=UpdateResult("error", "检查更新超时（离线或网络较慢），已跳过")))
        deploy.maybe_update()  # 不应抛异常

    def test_run_both_updates_before_starting(self):
        self.override(deploy, "start_llbot", lambda: None)
        self.override(deploy, "start_tts", lambda: None)
        self.override(deploy, "start_bot", Mock(return_value=None))
        update = self.override(deploy, "maybe_update", Mock())
        deploy.run_both()
        update.assert_called_once()

    def test_run_both_skips_update_when_disabled_or_running(self):
        self.override(deploy, "start_llbot", lambda: None)
        self.override(deploy, "start_tts", lambda: None)
        self.override(deploy, "start_bot", Mock(return_value=None))
        update = self.override(deploy, "maybe_update", Mock())
        with patch.dict(os.environ, {deploy.SKIP_ENV: "1"}):
            deploy.run_both()
        update.assert_not_called()

    def test_create_desktop_shortcut_writes_launcher(self):
        project = self.root / "project"
        project.mkdir()
        self.override(deploy, "ROOT", project)
        desktop = self.root / "Desktop"
        desktop.mkdir()
        target = deploy.create_desktop_shortcut(desktop)
        self.assertIsNotNone(target)
        self.assertEqual(target, desktop / deploy.SHORTCUT_NAME)
        content = target.read_text(encoding="utf-8")
        self.assertIn(str(project), content)
        self.assertIn(".venv\\Scripts\\python.exe", content)
        self.assertIn("deploy.py run", content)
        self.assertTrue((project / deploy.SHORTCUT_MARKER_NAME).is_file())
        self.assertEqual(deploy.create_desktop_shortcut(desktop), target)  # 幂等覆盖

    def test_ensure_desktop_shortcut_repairs_after_project_moved(self):
        old = self.root / "old"
        old.mkdir()
        desktop = self.root / "Desktop"
        desktop.mkdir()
        with patch.object(deploy, "ROOT", old):
            target = deploy.create_desktop_shortcut(desktop)
        moved = self.root / "moved"
        moved.mkdir()
        (old / deploy.SHORTCUT_MARKER_NAME).replace(moved / deploy.SHORTCUT_MARKER_NAME)
        with patch.object(deploy, "ROOT", moved):
            repaired = deploy.ensure_desktop_shortcut()
        self.assertEqual(repaired, target)
        self.assertIn(str(moved), target.read_text(encoding="utf-8"))

    def test_ensure_desktop_shortcut_respects_user_deletion(self):
        project = self.root / "project"
        project.mkdir()
        desktop = self.root / "Desktop"
        desktop.mkdir()
        with patch.object(deploy, "ROOT", project):
            target = deploy.create_desktop_shortcut(desktop)
            self.assertIsNotNone(target)
            target.unlink()
            self.assertIsNone(deploy.ensure_desktop_shortcut())
            self.assertFalse((project / deploy.SHORTCUT_MARKER_NAME).exists())

    def test_finish_setup_offers_desktop_shortcut(self):
        self.override(deploy, "configure", Mock())
        self.override(deploy, "install_llbot", Mock())
        self.override(deploy, "doctor", Mock(return_value=0))
        self.override(deploy, "ask_yes_no", lambda *args, **kwargs: True)
        shortcut = self.override(deploy, "create_desktop_shortcut", Mock(return_value=self.root / "启动.bat"))
        self.assertEqual(deploy._finish_setup(), 0)
        shortcut.assert_called_once()

    def test_finish_setup_does_not_offer_shortcut_when_checks_fail(self):
        self.override(deploy, "configure", Mock())
        self.override(deploy, "install_llbot", Mock())
        self.override(deploy, "doctor", Mock(return_value=1))
        shortcut = self.override(deploy, "create_desktop_shortcut", Mock())
        self.assertEqual(deploy._finish_setup(), 1)
        shortcut.assert_not_called()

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
    def test_powershell_bootstraps_old_zip_then_stops_on_new_setup_failure(self):
        project = self.root / "old ZIP"
        project.mkdir()
        (project / "deploy.py").write_text("raise SystemExit('old deploy executed!')\n", encoding="utf-8")
        (project / "persona.yaml").write_bytes(b"# original\r\nname: mine\r\n")
        sha = "a"*40
        archive = self.root / "release.zip"
        with zipfile.ZipFile(archive, "w") as bundle:
            top = "Penguin-SAMA-Penguin-Bot-" + sha[:7] + "/"
            for path in ("bot/__init__.py", "bot/updater.py", "bot/run_status.py"):
                bundle.write(deploy.ROOT / path, top + path)
            for path, content in {"main.py": "", "requirements.txt": "", "persona.example.yaml": "name: example",
                                  "persona.yaml": "name: release", "deploy.py": "raise SystemExit(17)\n"}.items():
                bundle.writestr(top + path, content)
        script = deploy.ROOT / "install.ps1"
        env = {k: v for k, v in os.environ.items() if k.upper() != "PATH"}
        env.update(PENGUIN_BOT_DIR=str(project), PATH=f"{Path(sys.executable).parent};{os.environ['PATH']}",
                   GITHUB_TOKEN="not-a-token", PENGUIN_BOT_REPO="Penguin-SAMA/Penguin-Bot", PENGUIN_BOT_BRANCH="main",
                   FAKE_ARCHIVE=str(archive), FAKE_SHA=sha, INSTALLER=str(script))
        wrapper = """
function Invoke-RestMethod { return @{sha=$env:FAKE_SHA} }
function Invoke-WebRequest($Uri, $Headers, $OutFile, [switch]$UseBasicParsing) {
    if (-not $Uri.EndsWith('/zipball/' + $env:FAKE_SHA)) { throw "unpinned URL" }
    Copy-Item -LiteralPath $env:FAKE_ARCHIVE -Destination $OutFile
}
& $env:INSTALLER
"""
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", wrapper],
            env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"deploy.py setup failed (exit code 17)", result.stderr)
        self.assertEqual((project / "persona.yaml").read_bytes(), b"# original\r\nname: mine\r\n")
        self.assertEqual(json.loads((project / ".update_state.json").read_bytes())["commit"], sha)
        self.assertFalse(list(self.root.glob(".penguin-install-*")))

    def test_start_llbot_ensures_plugin_temp_dir(self):
        llbot_dir = self.root / "llbot"
        llbot_data = llbot_dir / "bin" / "llbot" / "data"
        llbot_data.mkdir(parents=True)
        self.override(deploy, "LLBOT_DIR", llbot_dir)
        self.override(deploy, "is_port_listening", lambda *a: True)
        self.override(deploy, "_llbot_webui_responds", lambda: True)
        deploy.start_llbot()
        self.assertTrue((llbot_data / "plugin-data" / "@luckylillia-dev+plugin-nt-protocol" / "temp").is_dir())

    @unittest.skipUnless(os.name == "nt", "Windows PowerShell integration")
    def test_interrupted_initial_clone_is_not_published_as_existing_install(self):
        project = self.root / "install"
        wrapper = """
function gh {
    $cloneDir = $args[3]
    New-Item -ItemType Directory -Force -Path $cloneDir | Out-Null
    [IO.File]::WriteAllText((Join-Path $cloneDir "deploy.py"), "partial clone")
    $global:LASTEXITCODE = 17
}
& $env:INSTALLER
"""
        env = {**os.environ, "GITHUB_TOKEN": "", "PENGUIN_BOT_DIR": str(project),
               "INSTALLER": str(deploy.ROOT / "install.ps1")}
        result = subprocess.run(
            ["powershell", "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", wrapper],
            env=env, stdin=subprocess.DEVNULL, capture_output=True, timeout=30,
        )
        self.assertNotEqual(result.returncode, 0)
        self.assertIn(b"gh repo clone failed (exit code 17)", result.stderr)
        self.assertFalse(project.exists())
        self.assertFalse(list(self.root.glob(".penguin-install-*")))
