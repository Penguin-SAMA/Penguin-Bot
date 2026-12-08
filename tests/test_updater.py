import io
import json
import os
import shutil
import subprocess
import sys
import unittest
import urllib.error
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from bot import updater


def ok(stdout="", returncode=0, stderr=""):
    return lambda root, args, timeout: subprocess.CompletedProcess([], returncode, stdout, stderr)


def failed(stderr="", returncode=1):
    return ok(stdout="", returncode=returncode, stderr=stderr)


def official_remote(root, args, timeout):
    return subprocess.CompletedProcess([], 0, "https://github.com/Penguin-SAMA/Penguin-Bot.git\n", "")


def archive_of(files: dict[str, str], commit: str) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as bundle:
        for rel, text in files.items():
            bundle.writestr(f"Penguin-Bot-{commit}/{rel}", text)
    return buffer.getvalue()


class UpdaterTests(unittest.TestCase):
    def setUp(self):
        # Windows TEMP may use an 8.3 alias; injected faults compare canonical paths.
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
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
            ("rev-parse", "--verify", "FETCH_HEAD^{commit}"): ok("b" * 40 + "\n"),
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
            return "c" * 40, archive_of({"deploy.py": "same\n"}, "c" * 40)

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
                    "persona.yaml": "THEIRS\n",
                    "custom/plugin.py": "keep local\n",
                    "data/bot.db": "THEIRS\n",
                    "personas/x/pack.yaml": "THEIRS\n",
                }, "d" * 40
            )

        result = updater.check_and_update(project, zip_fetcher=fetcher)
        self.assertEqual(result.status, "updated")
        self.assertEqual((project / "deploy.py").read_text(encoding="utf-8"), "new\n")
        self.assertTrue((project / "bot" / "new.py").is_file())
        self.assertEqual((project / "config.yaml").read_text(encoding="utf-8"), "mine\n")
        self.assertFalse((project / "data" / "bot.db").exists())
        self.assertFalse((project / "personas").exists())
        self.assertFalse((project / "persona.yaml").exists())
        self.assertFalse((project / "custom").exists())
        changes, = (project / "data" / "update_backup").glob("*/CHANGES.txt")
        self.assertEqual(set(changes.read_text(encoding="utf-8").splitlines()), {"deploy.py", "bot/new.py"})
        self.assertTrue((project / updater.MARKER_NAME).is_file())

    def test_archive_install_detects_requirements_change(self):
        project = self.root / "archive"
        project.mkdir()
        (project / "requirements.txt").write_text("pyyaml>=6.0\n", encoding="utf-8")

        def fetcher(timeout):
            return "e" * 40, archive_of({"requirements.txt": "openai>=1.50.0\n", "deploy.py": "new\n"}, "e" * 40)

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

    def test_fetch_pins_zip_to_api_commit_or_does_not_download(self):
        sha = "c" * 40
        with patch.object(updater, "_http_get", side_effect=[json.dumps({"sha": sha}).encode(), b"zip"]) as get:
            self.assertEqual(updater._default_fetcher(5), (sha, b"zip"))
            self.assertEqual(get.call_args.args[0], f"https://codeload.github.com/{updater.GITHUB_REPO}/zip/{sha}")
        root = self.root / "archive"
        root.mkdir()
        with patch.object(updater, "_http_get", return_value=b"{}") as get:
            self.assertEqual(updater.check_and_update(root).status, "unavailable")
            get.assert_called_once()

    def test_wrong_snapshot_leaves_files_and_marker_untouched(self):
        with TemporaryDirectory() as empty:
            root = Path(empty)
            result = updater.check_and_update(root, zip_fetcher=lambda _: ("c"*40, archive_of({"bot/new.py": ""}, "d"*40)))
            self.assertEqual(result.status, "error")
            self.assertFalse((root / "bot").exists())
            self.assertFalse((root / updater.MARKER_NAME).exists())

    def test_interruption_restores_original_files_before_next_launch(self):
        self.exercise_rollback(KeyboardInterrupt())

    def test_failed_write_rolls_back_without_advancing_marker(self):
        self.exercise_rollback(OSError("disk busy"))

    def exercise_rollback(self, failure):
        root = self.root / "archive"
        root.mkdir()
        (root / "main.py").write_bytes(b"old")
        marker = root / updater.MARKER_NAME
        marker.write_bytes(b'{"commit":"old"}')
        archive = archive_of({"bot/new.py": "added", "main.py": "new"}, "b"*40)
        replace = updater.os.replace

        def interrupt(source, target):
            if Path(target) == marker:
                raise failure
            replace(source, target)

        with patch.object(updater.os, "replace", interrupt):
            if isinstance(failure, KeyboardInterrupt):
                with self.assertRaises(KeyboardInterrupt):
                    updater.check_and_update(root, zip_fetcher=lambda _: ("b"*40, archive))
            else:
                self.assertEqual(updater.check_and_update(root, zip_fetcher=lambda _: ("b"*40, archive)).status, "error")
        if isinstance(failure, KeyboardInterrupt):
            self.assertEqual(updater.recover_pending_update(root).status, "recovered")
        self.assertEqual((root / "main.py").read_bytes(), b"old")
        self.assertFalse((root / "bot/new.py").exists())
        self.assertEqual(marker.read_bytes(), b'{"commit":"old"}')

    def test_requires_git_executable(self):
        run, calls = self.make_runner({})
        result = updater.check_and_update(self.root, runner=run, which=lambda name: None)
        self.assertEqual(result.status, "error")
        self.assertIn("找不到 git 命令", result.detail)
        self.assertEqual(calls, [])

    def test_committed_zip_recovers_requirements_without_reverting_files(self):
        project = self.root / "archive"
        project.mkdir()
        sha = "b"*40
        pending = project / updater._PENDING
        real_unlink = Path.unlink

        def stop_after_commit(path, *args, **kwargs):
            if path == pending:
                raise KeyboardInterrupt
            return real_unlink(path, *args, **kwargs)

        with patch.object(Path, "unlink", stop_after_commit), self.assertRaises(KeyboardInterrupt):
            updater.check_and_update(project, zip_fetcher=lambda _: (sha, archive_of({"requirements.txt": "new"}, sha)))
        recovered = updater.recover_pending_update(project)
        self.assertEqual((recovered.status, recovered.new_commit, recovered.requirements_changed), ("recovered", sha, True))
        self.assertEqual((project / "requirements.txt").read_bytes(), b"new")
        self.assertIsNone(updater.recover_pending_update(project))

    def test_no_update_entrypoints_block_before_loading_application_on_bad_journal(self):
        project = self.root / "archive"
        pending = project / updater._PENDING
        pending.parent.mkdir(parents=True)
        pending.write_bytes(b"interrupted!")
        (project / "bot").mkdir()
        source = Path(updater.__file__).resolve().parent.parent
        for path in ("main.py", "deploy.py", "bot/__init__.py", "bot/updater.py"):
            shutil.copyfile(source / path, project / path)
        for args in (["deploy.py", "run", "--no-update"], ["main.py"]):
            proc = subprocess.run([sys.executable, "-B", *args], cwd=project, capture_output=True,
                                  env={**os.environ, updater.SKIP_ENV: "1", "PYTHONIOENCODING": "utf-8"}, timeout=10)
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn(b"data/update_backup/", proc.stderr)
            self.assertNotIn(b"ModuleNotFoundError", proc.stderr)
            self.assertEqual(pending.read_bytes(), b"interrupted!")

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
        overrides[("rev-list", "--count", "HEAD.." + "b"*40)] = ok("0\n")
        result, calls = self.check(overrides)
        self.assertEqual(result.status, "up-to-date")
        self.assertIn("aaaaaaaa", result.detail)
        self.assertFalse(result.requirements_changed)
        self.assertNotIn(("pull", "--ff-only", "--quiet", "origin", "main"), calls)

    def test_installer_does_not_run_setup_from_unmatched_local_ahead_commit(self):
        target = "b"*40
        overrides = self.base_overrides()
        overrides[("rev-parse", "HEAD")] = ok("a"*40)
        overrides[("rev-list", "--count", "HEAD.." + target)] = ok("0")
        runner, _ = self.make_runner(overrides)
        result = updater._update_from_git(self.root, runner=runner, which=lambda _: "git", timeout=1,
                                          expected_target=target)
        self.assertEqual(result.status, "skipped")

    def test_only_unstaged_legacy_persona_edit_allows_unrelated_git_update(self):
        before, target = "a"*40, "b"*40
        overrides = self.base_overrides()
        original = b"# edited\r\nname: local\r\n"
        (self.root / "persona.yaml").write_bytes(original)
        overrides[("status", "--porcelain", "--untracked-files=no")] = ok(" M persona.yaml\n")
        heads = iter((before, target))
        overrides[("rev-parse", "HEAD")] = lambda *a: subprocess.CompletedProcess([], 0, next(heads), "")
        overrides[("rev-list", "--count", "HEAD.." + target)] = ok("1")
        overrides[("diff", "--no-renames", "--name-only", "-z", before, target)] = ok("main.py\0")
        result, calls = self.check(overrides)
        self.assertEqual(result.status, "updated")
        self.assertFalse(any(c[0] in {"stash", "add", "rm", "restore", "update-index"} for c in calls))
        self.assertEqual((self.root / "persona.yaml").read_bytes(), original)

    def test_upstream_change_or_deletion_of_persona_never_merges(self):
        before, target = "a"*40, "b"*40
        for status in ("", " M persona.yaml\n"):
            overrides = self.base_overrides()
            overrides[("status", "--porcelain", "--untracked-files=no")] = ok(status)
            overrides[("rev-parse", "HEAD")] = ok(before)
            overrides[("rev-list", "--count", "HEAD.." + target)] = ok("1")
            overrides[("diff", "--no-renames", "--name-only", "-z", before, target)] = ok("persona.yaml\0")
            result, calls = self.check(overrides)
            self.assertEqual(result.status, "skipped")
            self.assertIn("persona.yaml", result.detail)
            self.assertFalse(any(c[0] == "merge" for c in calls))

    @unittest.skipUnless(shutil.which("git"), "requires git")
    def test_isolated_git_preserves_index_entry_and_manuscript_on_fast_forward(self):
        # Two disposable repositories exercise a real fetch and fast-forward,
        # independently of the test runner's history, remotes or installation type.
        source = self.root / "fixture-origin"
        source.mkdir()
        def git(*args):
            return subprocess.run(
                ["git", "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                 "-c", "commit.gpgSign=false", "-c", "core.hooksPath=disabled-hooks", *args],
                cwd=source, check=True, capture_output=True, text=True, timeout=15,
            ).stdout.strip()

        git("init", "--quiet", "-b", "main")
        (source / "persona.yaml").write_bytes(b"name: original\n")
        (source / "main.py").write_bytes(b"# before\n")
        git("add", "persona.yaml", "main.py")
        git("commit", "--quiet", "-m", "fixture base")
        project = self.root / "isolated-git"
        git("clone", "--quiet", "--no-hardlinks", str(source), str(project))
        (source / "main.py").write_bytes(b"# after\n")
        git("commit", "--quiet", "-am", "fixture release")
        sha = git("rev-parse", "HEAD")
        # git merge can otherwise auto-stash local edits if the user enabled this option.
        updater._git(project, ["config", "merge.autoStash", "true"], 10).check_returncode()
        local = project / "persona.yaml"
        original = b"# mine\r\nname: local\r\n"
        local.write_bytes(original)
        entry = updater._git(project, ["ls-files", "--stage", "--", local.name], 10).stdout

        def offline_git(root, args, timeout):
            if args[0] == "remote":
                return official_remote(root, args, timeout)
            return updater._git(root, args, timeout)

        result = updater.check_and_update(project, runner=offline_git)
        self.assertEqual((result.status, result.new_commit), ("updated", sha), result.detail)
        self.assertEqual(local.read_bytes(), original)
        self.assertEqual(updater._git(project, ["ls-files", "--stage", "--", local.name], 10).stdout, entry)
        self.assertEqual(updater._git(project, ["status", "--porcelain", "--untracked-files=no"], 10).stdout,
                         " M persona.yaml\n")

    def test_staged_persona_deleted_persona_or_other_edits_still_skip(self):
        for status in ("M  persona.yaml\n", " D persona.yaml\n", " M persona.yaml\n M main.py\n"):
            overrides = self.base_overrides()
            overrides[("status", "--porcelain", "--untracked-files=no")] = ok(status)
            result, calls = self.check(overrides)
            self.assertEqual(result.status, "skipped")
            self.assertFalse(any(c[0] == "fetch" for c in calls))

    def test_updates_and_detects_requirements_change(self):
        state = {"head": "a" * 40}
        overrides = self.base_overrides()
        overrides[("rev-parse", "HEAD")] = lambda root, args, timeout: subprocess.CompletedProcess([], 0, state["head"] + "\n", "")
        overrides[("rev-list", "--count", "HEAD.." + "b"*40)] = ok("2\n")

        def pull(root, args, timeout):
            state["head"] = "b" * 40
            (root / "requirements.txt").write_text("openai>=1.50.0\n", encoding="utf-8")
            return subprocess.CompletedProcess([], 0, "", "")

        overrides[("merge", "--ff-only", "--no-autostash", "--no-overwrite-ignore", "--quiet", "b"*40)] = pull
        result, calls = self.check(overrides)
        self.assertEqual(result.status, "updated")
        self.assertEqual((result.old_commit, result.new_commit), ("a" * 40, "b" * 40))
        self.assertTrue(result.requirements_changed)
        self.assertIn(("fetch", "--quiet", "origin", "main"), calls)
        self.assertFalse(any(args[0] == "pull" for args in calls))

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
        overrides[("rev-list", "--count", "HEAD.." + "b"*40)] = ok("1\n")
        overrides[("merge", "--ff-only", "--no-autostash", "--no-overwrite-ignore", "--quiet", "b"*40)] = failed("fatal: Not possible to fast-forward\n")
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
