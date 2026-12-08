from __future__ import annotations

import json
import os
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from bot import persona_pack, updater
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
        self.assertEqual(load_persona(self.data / "active_persona" / "persona.yaml").name, name)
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
        local = self.root / "persona.yaml"
        original = b"# user notes\r\nname: local\r\n"
        local.write_bytes(original)
        persona_pack.apply_pack(self.old, self.root)
        active = (self.data / persona_pack.ACTIVE_PACK_FILE).read_bytes()
        with persona_pack.activate_pack(self.new, self.root, owner_call="Boss") as result:
            self.assertEqual(result.pack_id, "same")
            self.assertEqual(result.owner_call, "Boss")
            self.assertEqual(Path(result.default_voice_path).read_bytes(), b"new")
            self.assert_view("new")
            self.assertEqual((self.data / persona_pack.ACTIVE_PACK_FILE).read_bytes(), active)
        self.assert_view("new")
        self.assertEqual(local.read_bytes(), original)
        self.assertEqual(persona_pack.read_active_pack(self.data)["source"], "pack")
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
            self.data / "active_persona" / "persona.yaml",
            self.kb / "_persona",
            self.stickers / "_persona",
            self.data / "persona_voices" / "same",
        ):
            self.assertFalse(path.exists(), path)
        self.assertIsNone(persona_pack.read_active_pack(self.data))

    def test_local_switch_and_failed_local_switch(self) -> None:
        local = self.root / "persona.yaml"
        local.write_bytes(b"# mine\r\nname: local\r\n")
        persona_pack.apply_pack(self.old, self.root)
        managed = self.data / "active_persona" / "persona.yaml"
        installed = managed.read_bytes()
        with self.assertRaisesRegex(RuntimeError, "index failed"):
            with persona_pack.activate_pack("@local", self.root):
                raise RuntimeError("index failed")
        self.assert_view("old")
        persona_pack.apply_pack("本地", self.root)
        self.assertFalse((self.kb / "_persona").exists())
        self.assertFalse((self.stickers / "_persona").exists())
        self.assertTrue((self.kb / "private.md").exists())
        self.assertEqual(persona_pack.read_active_pack(self.data)["id"], "@local")
        self.assertEqual(persona_pack.read_active_pack(self.data)["source"], "local")
        self.assertEqual(managed.read_bytes(), installed)
        self.assertEqual(local.read_bytes(), b"# mine\r\nname: local\r\n")

    def test_migration_uses_only_installed_state_and_is_idempotent(self) -> None:
        local = self.root / "my-persona.yaml"
        original = b"# edited after ZIP import\r\nname: mine\r\nowner_call: custom\r\n"
        local.write_bytes(original)
        state = self.root / "custom-state"
        state.mkdir()
        wav = state / "custom.wav"
        wav.write_bytes(b"voice")
        meta = {"id": "removed-zip", "title": "Gone", "persona_name": "outdated",
                "owner_call": "outdated", "default_voice_path": str(wav), "default_prompt_text": "hi",
                "emotion_refs": {"joy": {"ref_audio_path": str(wav), "prompt_text": "happy"}}}
        (state / "active_persona_pack.json").write_text(json.dumps(meta), encoding="utf-8")
        persona, active = persona_pack.load_selected_persona(local, state)
        self.assertEqual((persona.name, persona.owner_call), ("mine", "custom"))
        self.assertEqual(active["emotion_refs"], meta["emotion_refs"])
        self.assertEqual(active["default_voice_path"], str(wav))
        managed = state / "active_persona" / "persona.yaml"
        self.assertEqual(managed.read_bytes(), original)
        self.assertEqual(local.read_bytes(), original)
        local.write_text("name: changed\n", encoding="utf-8")
        again, pointer = persona_pack.load_selected_persona(local, state)
        self.assertEqual(again, persona)
        self.assertEqual(pointer, active)
        self.assertEqual([p.read_bytes() for p in (state / "backups").iterdir()], [original])

    def test_candidate_without_optional_assets_removes_only_managed_resources(self) -> None:
        persona_pack.apply_pack(self.old, self.root)
        with persona_pack.activate_pack(self.other, self.root) as result:
            self.assertEqual(result.default_voice_path, "")
            self.assertFalse((self.kb / "_persona").exists())
            self.assertFalse((self.stickers / "_persona").exists())
        self.assertTrue((self.kb / "private.md").exists())
        self.assertTrue((self.stickers / "private.png").exists())
        self.assertTrue((self.data / "persona_voices" / "same" / "old.wav").exists())

    def test_old_rollback_never_replaces_root_and_preserves_old_installed_pack(self) -> None:
        local = self.root / "persona.yaml"
        original = b"# user saved after interruption\r\nname: personal\r\n"
        local.write_bytes(original)
        journal = self.data / ".persona_pack_activation"
        journal.mkdir(parents=True)
        pointer = self.data / "active_persona_pack.json"
        (journal / "backup-0").write_bytes(b"# previous installed pack\r\nname: previous\r\n")
        (journal / "backup-4").write_text('{"id":"previous-zip"}', encoding="utf-8")
        targets = [(local, "file"), (self.kb / "_persona", "absent"),
                   (self.stickers / "_persona", "absent"), (self.data / "persona_voices/x", "absent"),
                   (pointer, "file")]
        (self.data / "persona_voices").mkdir()
        (journal / "journal.json").write_text(json.dumps({
            "activation_id": "f"*32, "targets": [(str(p), k) for p, k in targets],
        }), encoding="utf-8")
        persona, active = persona_pack.load_selected_persona(local, self.data)
        self.assertEqual(local.read_bytes(), original)
        self.assertEqual((persona.name, active["id"]), ("previous", "previous-zip"))
        self.assertFalse(journal.exists())
        self.assertIn(b"# previous installed pack\r\nname: previous\r\n",
                      [p.read_bytes() for p in (self.data / "backups").iterdir()])

    def test_legacy_digest_backup_is_verified_before_it_is_used(self) -> None:
        import hashlib

        local = self.root / "persona.yaml"
        local.write_bytes(b"name: original\n")
        backup_dir = self.data / "backups"
        backup_dir.mkdir(parents=True)
        digest = hashlib.sha256(local.read_bytes()).hexdigest()
        (backup_dir / f"persona.yaml.{digest}").write_bytes(b"name: wrong\n")
        (self.data / "active_persona_pack.json").write_text('{"id":"removed-pack"}', encoding="utf-8")
        with self.assertRaises((OSError, ValueError)):
            persona_pack.load_selected_persona(local, self.data)
        self.assertFalse((self.data / persona_pack.ACTIVE_PACK_FILE).exists())
        self.assertEqual(local.read_bytes(), b"name: original\n")

    def test_committed_legacy_journal_keeps_both_manuscripts_across_retry(self) -> None:
        local = self.root / "persona.yaml"
        local.write_bytes(b"# current\nname: current\n")
        journal = self.data / ".persona_pack_activation"
        journal.mkdir(parents=True)
        old = b"# before the old switch\r\nname: before\r\n"
        (journal / "backup-0").write_bytes(old)
        pointer = self.data / "active_persona_pack.json"
        activation = "d"*32
        pointer.write_text(json.dumps({"id": "removed-pack", "activation_id": activation}), encoding="utf-8")
        targets = [(local, "file"), (self.kb / "_persona", "absent"),
                   (self.stickers / "_persona", "absent"), (self.data / "persona_voices/x", "absent"),
                   (pointer, "absent")]
        (journal / "journal.json").write_text(json.dumps({
            "activation_id": activation, "targets": [(str(p), k) for p, k in targets],
        }), encoding="utf-8")
        with patch.object(persona_pack, "_retire_journal", side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            persona_pack.load_selected_persona(local, self.data)
        self.assertTrue(journal.exists())
        persona, active = persona_pack.load_selected_persona(local, self.data)
        self.assertEqual((persona.name, active["id"]), ("current", "removed-pack"))
        self.assertEqual(local.read_bytes(), b"# current\nname: current\n")
        self.assertEqual({p.read_bytes() for p in (self.data / "backups").iterdir()}, {old, local.read_bytes()})

    def test_explicit_local_switch_seeds_missing_manuscript_once(self) -> None:
        example = self.root / "persona.example.yaml"
        original = b"# sample\r\nname: sample\r\n"
        example.write_bytes(original)
        persona_pack.apply_pack("@local", self.root)
        local = self.root / "persona.yaml"
        self.assertEqual(local.read_bytes(), original)
        local.write_bytes(b"# edited\nname: edited\n")
        persona_pack.apply_pack("@local", self.root)
        self.assertEqual(local.read_bytes(), b"# edited\nname: edited\n")

    def test_interrupted_zip_bootstrap_retries_before_migrating_legacy_persona(self) -> None:
        # A previous installer cannot run this old deploy.py; the bootstrap must
        # settle its code transaction using the new snapshot, without launching it.
        original = b"# installed ZIP, edited after import\r\nname: original\r\n"
        local = self.root / "persona.yaml"
        local.write_bytes(original)
        (self.root / "deploy.py").write_text("raise SystemExit('old deploy')\n", encoding="utf-8")
        self.data.mkdir()
        (self.data / "active_persona_pack.json").write_text('{"id":"gone-zip"}', encoding="utf-8")
        with TemporaryDirectory() as temp:
            snapshot = Path(temp)
            (snapshot / "bot").mkdir()
            for path in ("bot/updater.py", "main.py", "deploy.py", "requirements.txt", "persona.example.yaml", "persona.yaml"):
                (snapshot / path).write_text("# release\n", encoding="utf-8")
            replace = os.replace
            installed = []

            def stop_before_marker(src, dst):
                dst = Path(dst)
                if dst == self.root / updater.MARKER_NAME:
                    raise KeyboardInterrupt
                if ".stage" in Path(src).parts and not dst.is_relative_to(self.data):
                    installed.append(dst.relative_to(self.root).as_posix())
                replace(src, dst)

            with patch.object(os, "replace", stop_before_marker), self.assertRaises(KeyboardInterrupt):
                updater.bootstrap_install(self.root, snapshot, "a"*40)
            self.assertEqual(installed[:3], ["bot/updater.py", "main.py", "deploy.py"])
            self.assertTrue((self.root / updater._PENDING).exists())
            self.assertEqual(updater.bootstrap_install(self.root, snapshot, "a"*40), 0)
        persona, active = persona_pack.load_selected_persona(local, self.data)
        self.assertEqual((persona.name, active["id"]), ("original", "gone-zip"))
        self.assertEqual((self.data / "active_persona/persona.yaml").read_bytes(), original)
        self.assertEqual(local.read_bytes(), original)
        self.assertFalse((self.root / updater._PENDING).exists())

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
