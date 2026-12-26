#!/usr/bin/env python3
"""Re-extracting a game with --force, using a fake package tool (no game needed)."""
import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import extract_games

INFO = dict(is_pkg=True, content_id="EP0000-CUSA00001_00-TEST", title_id="CUSA00001", title="Test")


class TestReextract(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.pkg = self.root / "a.pkg"
        self.pkg.write_bytes(b"x")
        self.tool = self.root / "tool"
        for name, value in (("inspect_pkg", lambda path: INFO), ("ensure_pkg_tool", lambda: self.tool)):
            patch = mock.patch.object(extract_games, name, value)
            patch.start()
            self.addCleanup(patch.stop)

    def extract(self, data, status=0, force=False):
        self.tool.write_text(f'#!/bin/sh\nmkdir -p "$2/CUSA00001"\nprintf {data} > "$2/CUSA00001/data.bin"\n'
                             f'printf "\\177ELF" > "$2/CUSA00001/eboot.bin"\nexit {status}\n')
        self.tool.chmod(0o755)
        with contextlib.redirect_stdout(io.StringIO()):
            return extract_games.extract_pkg(self.pkg, self.root / "games", force=force)

    def check(self, game, data):
        self.assertEqual((game / "data.bin").read_text(), data)
        self.assertEqual((game / "vfs_root" / "save.dat").read_text(), "progress")
        self.assertTrue((game / "eboot.elf").is_file())
        self.assertEqual((game.parent / "CUSA00001").resolve(), game.resolve())
        self.assertEqual({p.name for p in game.parent.iterdir()}, {"CUSA00001", INFO["content_id"]})

    def test_force_replaces_the_game_and_keeps_saves(self):
        game = self.extract("one")
        (game / "vfs_root" / "save.dat").write_text("progress")
        self.assertEqual(self.extract("two", force=True), game)
        self.check(game, "two")
        self.assertEqual(self.extract("three", force=True), game)
        self.check(game, "three")

    def test_failed_reextraction_keeps_the_old_game(self):
        game = self.extract("one")
        (game / "vfs_root" / "save.dat").write_text("progress")
        self.assertIsNone(self.extract("broken", status=1, force=True))
        self.check(game, "one")

    def test_failure_keeps_a_game_stored_under_its_title_id(self):
        game = self.root / "games" / "test" / "CUSA00001"
        with mock.patch.object(extract_games, "make_game_slug", lambda *args: "test"):
            game.mkdir(parents=True)
            (game / "save.dat").write_text("progress")
            self.assertIsNone(self.extract("broken", status=1, force=True))
        self.assertEqual((game / "save.dat").read_text(), "progress")


if __name__ == "__main__":
    unittest.main()
