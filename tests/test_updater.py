import io
import subprocess
import unittest
import urllib.error
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

from bot import updater


def ok(stdout="", returncode=0, stderr=""):
    return lambda root, args, timeout: subprocess.CompletedProcess([], returncode, stdout, stderr)


def failed(stderr="", returncode=1):
    return ok(stdout="", returncode=returncode, stderr=stderr)


def official_remote(root, args, timeout):
    return subprocess.CompletedProcess([], 0, "https://github.com/Penguin-SAMA/Penguin-Bot.git\n", "")


def archive_of(files: dict[str, str]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for rel, text in files.items():
            bundle.writestr(f"Penguin-Bot-main/{rel}", text)
    return buffer.getvalue()


class UpdaterTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory()))
        (self.root / ".git").mkdir()
        (self.root / "requirements.txt").write_text("pyyaml>=6.0\n", encoding="utf-8")

    def make_runner(self, overrides):
        calls = []

        def run(root, args, timeout):
            calls.append(tuple(args))
            handler = overrides.get(tuple(args))
            if handler is None:
                return subprocess.CompletedProcess([], 0, "", "")
            return handler(root, args, timeout)

        return run, calls

    def base_overrides(self):
        return {
            ("remote", "get-url", "origin"): official_remote,
            ("rev-parse", "--abbrev-ref", "HEAD"): ok("main\n"),
            ("status", "--porcelain", "--untracked-files=no"): ok(""),
        }

    def check(self, overrides, **kwargs):
        run, calls = self.make_runner(overrides)
        result = updater.check_and_update(self.root, runner=run, which=lambda name: "git", **kwargs)
        return result, calls

    def test_archive_install_reports_unavailable_when_private(self):
        with TemporaryDirectory() as empty:
            def denied(timeout):
                raise urllib.error.HTTPError(updater.ZIP_URL, 404, "Not Found", None, None)

            result = updater.check_and_update(Path(empty), zip_fetcher=denied)
        self.assertEqual(result.status, "unavailable")
        self.assertIn("无法匿名更新", result.detail)

    def test_archive_install_up_to_date(self):
        project = self.root / "archive"
        project.mkdir()
        (project / "deploy.py").write_text("same\n", encoding="utf-8")

        def fetcher(timeout):
            return "c" * 40, archive_of({"deploy.py": "same\n"})

        result = updater.check_and_update(project, zip_fetcher=fetcher)
        self.assertEqual(result.status, "up-to-date")
        self.assertIn("cccccccc", result.detail)
        self.assertTrue((project / updater.MARKER_NAME).is_file())

    def test_archive_install_updates_code_but_not_user_data(self):
        project = self.root / "archive"
        project.mkdir()
        (project / "deploy.py").write_text("old\n", encoding="utf-8")
        (project / "config.yaml").write_text("mine\n", encoding="utf-8")
        (project / "data").mkdir()

        def fetcher(timeout):
            return "d" * 40, archive_of(
                {
                    "deploy.py": "new\n",
                    "bot/new.py": "# new module\n",
                    "config.yaml": "THEIRS\n",
                    "data/bot.db": "THEIRS\n",
                    "personas/x/pack.yaml": "THEIRS\n",
                }
            )

        result = updater.check_and_update(project, zip_fetcher=fetcher)
        self.assertEqual(result.status, "updated")
        self.assertEqual((project / "deploy.py").read_text(encoding="utf-8"), "new\n")
        self.assertTrue((project / "bot" / "new.py").is_file())
        self.assertEqual((project / "config.yaml").read_text(encoding="utf-8"), "mine\n")
        self.assertFalse((project / "data" / "bot.db").exists())
        self.assertFalse((project / "personas").exists())
        self.assertTrue((project / updater.MARKER_NAME).is_file())

    def test_archive_install_detects_requirements_change(self):
        project = self.root / "archive"
        project.mkdir()
        (project / "requirements.txt").write_text("pyyaml>=6.0\n", encoding="utf-8")

        def fetcher(timeout):
            return "e" * 40, archive_of({"requirements.txt": "openai>=1.50.0\n", "deploy.py": "new\n"})

        result = updater.check_and_update(project, zip_fetcher=fetcher)
        self.assertEqual(result.status, "updated")
        self.assertTrue(result.requirements_changed)

    def test_archive_install_download_failure_is_error(self):
        with TemporaryDirectory() as empty:
            def boom(timeout):
                raise OSError("network down")

            result = updater.check_and_update(Path(empty), zip_fetcher=boom)
        self.assertEqual(result.status, "error")
        self.assertIn("network down", result.detail)

    def test_requires_git_executable(self):
        run, calls = self.make_runner({})
        result = updater.check_and_update(self.root, runner=run, which=lambda name: None)
        self.assertEqual(result.status, "error")
        self.assertIn("找不到 git 命令", result.detail)
        self.assertEqual(calls, [])

    def test_rejects_non_official_remote(self):
        overrides = self.base_overrides()
        overrides[("remote", "get-url", "origin")] = ok("https://github.com/someone/fork.git\n")
        result, _ = self.check(overrides)
        self.assertEqual(result.status, "unavailable")
        self.assertIn("更新源不是", result.detail)

    def test_skips_other_branch(self):
        overrides = self.base_overrides()
        overrides[("rev-parse", "--abbrev-ref", "HEAD")] = ok("dev\n")
        result, _ = self.check(overrides)
        self.assertEqual(result.status, "skipped")

    def test_skips_dirty_worktree(self):
        overrides = self.base_overrides()
        overrides[("status", "--porcelain", "--untracked-files=no")] = ok(" M deploy.py\n")
        result, calls = self.check(overrides)
        self.assertEqual(result.status, "skipped")
        self.assertNotIn(("fetch", "--quiet", "origin", "main"), calls)

    def test_up_to_date(self):
        overrides = self.base_overrides()
        overrides[("rev-parse", "HEAD")] = ok("a" * 40 + "\n")
        overrides[("rev-list", "--count", "HEAD..origin/main")] = ok("0\n")
        result, calls = self.check(overrides)
        self.assertEqual(result.status, "up-to-date")
        self.assertIn("aaaaaaaa", result.detail)
        self.assertFalse(result.requirements_changed)
        self.assertNotIn(("pull", "--ff-only", "--quiet", "origin", "main"), calls)

    def test_updates_and_detects_requirements_change(self):
        state = {"head": "a" * 40}
        overrides = self.base_overrides()
        overrides[("rev-parse", "HEAD")] = lambda root, args, timeout: subprocess.CompletedProcess([], 0, state["head"] + "\n", "")
        overrides[("rev-list", "--count", "HEAD..origin/main")] = ok("2\n")

        def pull(root, args, timeout):
            state["head"] = "b" * 40
            (root / "requirements.txt").write_text("openai>=1.50.0\n", encoding="utf-8")
            return subprocess.CompletedProcess([], 0, "", "")

        overrides[("pull", "--ff-only", "--quiet", "origin", "main")] = pull
        result, calls = self.check(overrides)
        self.assertEqual(result.status, "updated")
        self.assertEqual((result.old_commit, result.new_commit), ("a" * 40, "b" * 40))
        self.assertTrue(result.requirements_changed)
        self.assertIn(("fetch", "--quiet", "origin", "main"), calls)

    def test_fetch_timeout_is_error(self):
        overrides = self.base_overrides()
        overrides[("rev-parse", "HEAD")] = ok("a" * 40 + "\n")

        def timing_out(root, args, timeout):
            raise subprocess.TimeoutExpired(["git"], timeout)

        overrides[("fetch", "--quiet", "origin", "main")] = timing_out
        result, _ = self.check(overrides)
        self.assertEqual(result.status, "error")
        self.assertIn("超时", result.detail)

    def test_pull_failure_reports_error_without_raising(self):
        overrides = self.base_overrides()
        overrides[("rev-parse", "HEAD")] = ok("a" * 40 + "\n")
        overrides[("rev-list", "--count", "HEAD..origin/main")] = ok("1\n")
        overrides[("pull", "--ff-only", "--quiet", "origin", "main")] = failed("fatal: Not possible to fast-forward\n")
        result, _ = self.check(overrides)
        self.assertEqual(result.status, "error")
        self.assertIn("fast-forward", result.detail)

    def test_install_requirements_failure_is_reported(self):
        from unittest.mock import patch

        with patch.object(updater.subprocess, "run", side_effect=OSError("pip missing")):
            ok_result, detail = updater.install_requirements(self.root, "python")
        self.assertFalse(ok_result)
        self.assertIn("pip missing", detail)


if __name__ == "__main__":
    unittest.main()
