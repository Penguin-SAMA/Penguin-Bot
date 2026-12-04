from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from bot import persona_pack
from bot.config import load_persona
from tests.support import make_png, write_config


class PersonaActivationTest(unittest.TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.data = self.root / "data"
        self.kb = self.root / "knowledge"
        self.stickers = self.root / "stickers"
        self.old = self.make_pack("old", "same")
        self.new = self.make_pack("new", "same")
        self.other = self.make_pack("other", "other", assets=False)
        self.kb.mkdir()
        self.stickers.mkdir()
        (self.kb / "private.md").write_text("private", encoding="utf-8")
        (self.stickers / "private.png").write_bytes(make_png((0, 0, 0)))

    def make_pack(self, name: str, pack_id: str, *, assets: bool = True) -> Path:
        pack = self.root / "personas" / name
        pack.mkdir(parents=True)
        manifest = f"id: {pack_id}\ntitle: {name}\nsummary: sample\n"
        if assets:
            manifest += f"default_voice:\n  file: {name}.wav\n  prompt_text: {name}\n"
            for folder in ("knowledge", "stickers", "voices"):
                (pack / folder).mkdir()
            (pack / "knowledge" / f"{name}.md").write_text(name, encoding="utf-8")
            (pack / "stickers" / f"{name}.png").write_bytes(make_png((50, 0, 0)))
            (pack / "voices" / f"{name}.wav").write_bytes(name.encode())
        (pack / "pack.yaml").write_text(manifest, encoding="utf-8")
        (pack / "persona.yaml").write_text(f"name: {name}\n", encoding="utf-8")
        return pack

    def assert_view(self, name: str) -> None:
        self.assertEqual(load_persona(self.root / "persona.yaml").name, name)
        # Match the recursive knowledge scanner, including its treatment of hidden paths.
        self.assertEqual(
            {p.relative_to(self.kb).as_posix() for p in self.kb.rglob("*.md")},
            {"private.md", f"_persona/{name}.md"},
        )
        self.assertEqual(
            {p.relative_to(self.stickers).as_posix() for p in self.stickers.rglob("*.png")},
            {"private.png", f"_persona/{name}.png"},
        )
        voice_dir = self.data / "persona_voices" / "same"
        self.assertEqual({p.name for p in voice_dir.iterdir()}, {f"{name}.wav"})
        self.assertEqual((voice_dir / f"{name}.wav").read_bytes(), name.encode())

    def test_candidate_metadata_commits_only_after_indexing(self) -> None:
        persona_pack.apply_pack(self.old, self.root)
        active = (self.data / persona_pack.ACTIVE_PACK_FILE).read_bytes()
        with persona_pack.activate_pack(self.new, self.root, owner_call="Boss") as result:
            self.assertEqual(result.pack_id, "same")
            self.assertEqual(result.owner_call, "Boss")
            self.assertEqual(Path(result.default_voice_path).read_bytes(), b"new")
            self.assert_view("new")
            self.assertEqual((self.data / persona_pack.ACTIVE_PACK_FILE).read_bytes(), active)
        self.assert_view("new")
        self.assertEqual(persona_pack.read_active_pack(self.data)["persona_name"], "new")
        self.assertFalse(persona_pack.recover_pack_activation(self.data))

    def test_index_failure_restores_same_id_persona_assets(self) -> None:
        persona_pack.apply_pack(self.old, self.root)
        with self.assertRaisesRegex(RuntimeError, "index failed"):
            with persona_pack.activate_pack(self.new, self.root):
                self.assert_view("new")
                raise RuntimeError("index failed")
        self.assert_view("old")
        self.assertEqual(persona_pack.read_active_pack(self.data)["persona_name"], "old")

    def test_pointer_write_failure_restores_all_working_files(self) -> None:
        persona_pack.apply_pack(self.old, self.root)
        original_replace = os.replace

        def fail_pointer_replace(src, dst):
            if Path(dst) == self.data / persona_pack.ACTIVE_PACK_FILE:
                raise OSError("pointer write failed")
            return original_replace(src, dst)

        with patch("bot.persona_pack.os.replace", side_effect=fail_pointer_replace):
            with self.assertRaisesRegex(OSError, "pointer write failed"):
                persona_pack.apply_pack(self.new, self.root)
        self.assert_view("old")
        self.assertEqual(persona_pack.read_active_pack(self.data)["persona_name"], "old")

    def test_index_commit_failure_restores_pointer_and_assets(self) -> None:
        persona_pack.apply_pack(self.old, self.root)

        def fail_commit():
            raise OSError("SQLite commit failed")

        with self.assertRaisesRegex(OSError, "SQLite commit failed"):
            with persona_pack.activate_pack(self.new, self.root, commit_indexes=fail_commit):
                self.assert_view("new")
        self.assert_view("old")
        active = persona_pack.read_active_pack(self.data)
        self.assertEqual(active["persona_name"], "old")
        self.assertEqual(Path(active["default_voice_path"]).read_bytes(), b"old")

    def test_offline_import_cannot_write_behind_live_bot(self) -> None:
        persona_pack.apply_pack(self.old, self.root)
        with persona_pack.pack_runtime_session(self.data):
            with self.assertRaisesRegex(RuntimeError, "/人设包 切换"):
                persona_pack._cli_main(["apply", str(self.new), "--root", str(self.root)])
        self.assert_view("old")

    def test_activation_rejects_overlapping_writers(self) -> None:
        persona_pack.apply_pack(self.old, self.root)
        with persona_pack.activate_pack(self.new, self.root):
            with self.assertRaises(RuntimeError):
                persona_pack.apply_pack(self.other, self.root)
            self.assert_view("new")
        self.assert_view("new")

    def test_invalid_candidate_does_not_replace_old_working_files(self) -> None:
        persona_pack.apply_pack(self.old, self.root)
        (self.new / "knowledge" / "new.md").write_bytes(b"\xff")
        with self.assertRaises(ValueError):
            persona_pack.apply_pack(self.new, self.root)
        self.assert_view("old")
        self.assertEqual(persona_pack.read_active_pack(self.data)["persona_name"], "old")

    def test_startup_recovers_after_process_exits_during_activation(self) -> None:
        subprocess_tmp = self.root / "subprocess-tmp"
        subprocess_tmp.mkdir()
        env = {**os.environ, "TEMP": str(subprocess_tmp), "TMP": str(subprocess_tmp), "TMPDIR": str(subprocess_tmp)}
        for interruption in ("install", "index", "rollback", "commit"):
            with self.subTest(interruption=interruption):
                persona_pack.apply_pack(self.old, self.root)
                script = """
import os
import sys
from pathlib import Path
from bot import persona_pack

root = Path(sys.argv[1])
interruption = sys.argv[2]
replace = os.replace
install = persona_pack._install_target
restore = persona_pack._restore_target
def install_and_exit(target, staged):
    install(target, staged)
    if target.name == "persona.yaml":
        os._exit(21)
def restore_and_exit(target, backup, kind):
    restore(target, backup, kind)
    if target.name == "persona.yaml":
        os._exit(21)
def commit_and_exit(src, dst):
    replace(src, dst)
    if Path(dst) == root / "data" / persona_pack.ACTIVE_PACK_FILE:
        os._exit(21)
if interruption == "install":
    persona_pack._install_target = install_and_exit
elif interruption == "rollback":
    persona_pack._restore_target = restore_and_exit
elif interruption == "commit":
    persona_pack.os.replace = commit_and_exit
with persona_pack.activate_pack(root / "personas" / "new", root):
    if interruption == "index":
        os._exit(21)
    if interruption == "rollback":
        raise RuntimeError("simulate index failure")
"""
                child = subprocess.run([sys.executable, "-c", script, str(self.root), interruption], env=env)
                self.assertEqual(child.returncode, 21)
                self.assertTrue(persona_pack.recover_pack_activation(self.data))
                expected = "new" if interruption == "commit" else "old"
                self.assert_view(expected)
                self.assertEqual(persona_pack.read_active_pack(self.data)["persona_name"], expected)
                self.assertFalse(persona_pack.recover_pack_activation(self.data))

    def test_first_activation_failure_keeps_missing_targets_missing(self) -> None:
        with self.assertRaisesRegex(RuntimeError, "index failed"):
            with persona_pack.activate_pack(self.new, self.root):
                raise RuntimeError("index failed")
        for path in (
            self.root / "persona.yaml",
            self.kb / "_persona",
            self.stickers / "_persona",
            self.data / "persona_voices" / "same",
        ):
            self.assertFalse(path.exists(), path)
        self.assertIsNone(persona_pack.read_active_pack(self.data))

    def test_candidate_without_optional_assets_removes_only_managed_resources(self) -> None:
        persona_pack.apply_pack(self.old, self.root)
        with persona_pack.activate_pack(self.other, self.root) as result:
            self.assertEqual(result.default_voice_path, "")
            self.assertFalse((self.kb / "_persona").exists())
            self.assertFalse((self.stickers / "_persona").exists())
        self.assertTrue((self.kb / "private.md").exists())
        self.assertTrue((self.stickers / "private.png").exists())
        self.assertTrue((self.data / "persona_voices" / "same" / "old.wav").exists())

    def test_cli_uses_root_config_paths(self) -> None:
        write_config(
            self.root,
            knowledge={"dir": "custom/knowledge"},
            stickers={"dir": "custom/stickers"},
            memory={"db_path": "custom/state/bot.db"},
        )
        proc = subprocess.run(
            [sys.executable, "-m", "bot.persona_pack", "apply", "new", "--root", str(self.root), "--json"],
            capture_output=True,
            encoding="utf-8",
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        custom = self.root / "custom"
        self.assertEqual(Path(json.loads(proc.stdout)["default_voice_path"]).read_bytes(), b"new")
        self.assertTrue((custom / "state" / "persona_voices" / "same" / "new.wav").exists())
        self.assertTrue((custom / "knowledge" / "_persona" / "new.md").exists())
        self.assertTrue((custom / "stickers" / "_persona" / "new.png").exists())
        self.assertEqual(persona_pack.read_active_pack(custom / "state")["id"], "same")
        self.assertIsNone(persona_pack.read_active_pack(self.data))
