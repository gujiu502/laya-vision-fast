from pathlib import Path
import json
import os
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

import pygame

import predict
from play_rhythm_live import check_events
from rhythm_live import CLOSE, Stage, Song


class VisualWorkflowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        pygame.display.init()
        pygame.font.init()

    @classmethod
    def tearDownClass(cls):
        pygame.quit()

    def test_current_rhythm_frames_keep_vision_markers(self):
        stage = Stage()
        song = Song(Path("synthetic.json"), Path("synthetic.wav"), "Synthetic Rhythm", 120,
                    3_000_000, 4, (500, 500, 500, 500), "synthetic")
        result = {"score": 3000, "great": 3, "ok": 0, "miss": 1}
        state = {"frame": {"now": 1_000_000, "notes": [{"lane": 0, "start_tick": 1_400_000}]}, "result": result}
        stage.draw(song, 1, state, 0, [0] * 4, None)
        self.assertEqual(stage.observe(), ([216], [], [], []))
        stage.draw(song, 1, state, 0, [0] * 4, None, complete=True)
        self.assertEqual(stage.observe(), ([216], [], [], []))

    def test_close_mouse_and_keyboard(self):
        Stage()
        for event in (pygame.event.Event(pygame.MOUSEBUTTONUP, pos=CLOSE.center, button=1),
                      pygame.event.Event(pygame.KEYDOWN, key=pygame.K_ESCAPE)):
            pygame.event.clear()
            pygame.event.post(event)
            with self.assertRaises(SystemExit) as error:
                check_events()
            self.assertEqual(error.exception.code, 0)

    def test_preflight_runs_without_checkpoint(self):
        with TemporaryDirectory() as temp:
            image = Path(temp) / "fixture.png"
            image.write_bytes(b"fixture")
            questions = Path(temp) / "questions.json"
            command = [sys.executable, "-B", str(Path(predict.__file__)), str(image), str(questions), "--validate-only"]
            questions.write_text('{"Which symbol is visible?": ["square", "circle"]}')
            valid = subprocess.run(command, text=True, capture_output=True, check=True)
            self.assertEqual(json.loads(valid.stdout), {"valid": True, "question_count": 1})
            questions.write_text("{broken")
            invalid = subprocess.run(command, text=True, capture_output=True)
            self.assertEqual(invalid.returncode, 2)
            self.assertIn("invalid JSON at line 1", invalid.stderr)
