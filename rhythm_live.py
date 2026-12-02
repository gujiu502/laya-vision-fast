"""Original four-lane rhythm game, soundtrack, and framebuffer observations."""

from dataclasses import dataclass
from pathlib import Path
import random
import wave

import numpy as np
import pygame

from evaluate_rhythm import json_dump, json_load


WIDTH, HEIGHT = 1024, 576
LEFT, TOP, LINE, LANE_WIDTH = 280, 36, 452, 108
KEYS = tuple("DFJK")
INK = (242, 240, 249)
MUTED = (164, 161, 180)
VIOLET = (202, 164, 255)
BG = (22, 20, 35)
PANEL = (36, 32, 52)
BORDER = (77, 67, 101)
GOOD = (145, 234, 189)
WARNING = (255, 207, 132)
CLOSE = pygame.Rect(33, 515, 154, 39)
MARKER = (197, 169, 252)
PATTERNS = ((2, 2, 4, 2, 2, 4), (2, 3, 3, 2, 4), (3, 1, 2, 2, 4), (2, 1, 3, 2, 2, 3))
TITLES = ("Glass Steps", "Jade Switchback", "Night Shuttle", "Prism Drift", "Afterimage")


@dataclass(frozen=True)
class Song:
    chart: Path
    wav: Path
    title: str
    bpm: int
    duration_us: int
    count: int
    speeds: tuple[int, ...]
    seed: str


def make_song(folder, index, seed):
    folder.mkdir()
    rng = random.Random(seed)
    bpm = (112, 128, 148, 166)[index] if index < 4 else rng.choice((139, 155, 173))
    beat = round(60_000_000 / bpm)
    title = TITLES[index]
    scale = ((0, 2, 3, 5, 7, 8, 10), (0, 2, 4, 6, 7, 9, 11), (0, 2, 3, 5, 7, 9, 10),
             (0, 2, 3, 5, 7, 8, 11), (0, 2, 4, 7, 9))[index]
    speeds = tuple(rng.randrange(395, 551) for _ in KEYS)
    note_time = 1_150_000
    last = [-1_000_000] * len(KEYS)
    notes = []
    for number in range(24 + 2 * index):
        lanes = [lane for lane, previous in enumerate(last) if note_time - previous >= 245_000]
        chord = index >= 3 and number % 8 == 5 and len(lanes) > 1
        for lane in rng.sample(lanes or sorted(range(4), key=last.__getitem__)[:1], 1 + int(chord)):
            degree = rng.randrange(len(scale))
            midi = 57 + index * 2 + scale[degree] + (12 if lane >= 2 else 0)
            notes.append((note_time, lane, midi))
            last[lane] = note_time
        units = (PATTERNS[index][number % len(PATTERNS[index])] if index < 4 else rng.choice((2, 2, 3, 3, 4)))
        note_time += beat * units // 4
    duration = notes[-1][0] + 950_000
    json_dump(folder / "chart.json", {
        "metadata": {"title": title, "subtitle": "", "artist": "Laya Rhythm", "charter": "Laya Rhythm",
                     "audio_path": "song.wav", "offset": 0, "difficulty_name": "Live", "difficulty_level": index + 1},
        "tempo_map": [{"tick": 0, "micros_per_quarter": beat}],
        "signatures": [{"tick": 0, "numerator": 4, "denominator": 4}],
        "lanes": [{"id": lane, "name": name, "role": "Generic"} for lane, name in enumerate(KEYS)],
        "branch_segments": [], "events": [],
        "objects": [{"id": i, "kind": "Tap", "start_tick": tick, "end_tick": tick,
                     "lane_or_region": {"Lane": lane}, "flags": 0, "required_hits": 1,
                     "slide_to": None, "branch_segment_id": None, "branch_route_id": 0}
                    for i, (tick, lane, _) in enumerate(notes, 1)],
    })
    rate = 44100
    frames = np.zeros((round(duration * rate / 1_000_000), 2), dtype=np.float32)
    t = np.arange(rate // 2) / rate
    envelope = (1 - np.exp(-400 * t)) * np.exp(-11 * t)
    for tick, lane, midi in notes:
        phase = 2 * np.pi * (440 * 2 ** ((midi - 69) / 12)) * t
        tone = (np.sin(phase) + 0.31 * np.sin(2 * phase) + 0.12 * np.sin(3 * phase)) * envelope * 0.24
        start = round(tick * rate / 1_000_000)
        pan = 0.25 + lane / 6
        frames[start:start + len(t)] += tone[:, None] * [1 - pan, pan]
    for tick in range(1_150_000, notes[-1][0], beat):
        phase = 2 * np.pi * 110 * 2 ** (index / 6) * t
        start = round(tick * rate / 1_000_000)
        frames[start:start + len(t)] += (0.095 * np.sin(phase) * envelope)[:, None]
    with wave.open(str(folder / "song.wav"), "wb") as stream:
        stream.setparams((2, 2, rate, 0, "NONE", "not compressed"))
        stream.writeframes((np.clip(frames, -1, 1) * 32767).astype("<i2").tobytes())
    json_dump(folder / "song.json", dict(title=title, bpm=bpm, duration_us=duration, count=len(notes),
                                        speeds=speeds, seed=f"{seed:016x}"))
    return load_song(folder)


def load_song(folder):
    return Song(folder / "chart.json", folder / "song.wav", **json_load(folder / "song.json"))


def accuracy(result, ignored, note_count):
    return result["score"] / (1000 * (note_count + ignored)) if note_count + ignored else 0.0


class Stage:
    def __init__(self):
        pygame.display.set_caption("Laya Rhythm · Live")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        icon = pygame.Surface((32, 32), pygame.SRCALPHA)
        pygame.draw.rect(icon, PANEL, icon.get_rect(), border_radius=7)
        for index, length in enumerate((10, 18, 13)):
            pygame.draw.line(icon, VIOLET, (7 + 8 * index, 25), (7 + 8 * index, 25 - length), 3)
        pygame.display.set_icon(icon)
        self.fonts = {pt: pygame.font.SysFont("Segoe UI", pt) for pt in (14, 16, 20, 24, 38, 48)}

    def text(self, msg, x, y, size=16, color=INK):
        self.screen.blit(self.fonts[size].render(str(msg), True, color), (x, y))

    def shell(self, interactive=True):
        self.screen.fill(BG)
        for panel in (pygame.Rect(16, 19, 248, 542), pygame.Rect(746, 19, 262, 542)):
            pygame.draw.rect(self.screen, PANEL, panel, border_radius=18)
            pygame.draw.rect(self.screen, BORDER, panel, width=1, border_radius=18)
        if interactive:
            pygame.draw.rect(self.screen, BORDER, CLOSE, border_radius=8)
            pygame.draw.rect(self.screen, VIOLET, CLOSE, width=1, border_radius=8)
            self.text("Close   Esc", CLOSE.x + 19, CLOSE.y + 9, 16)

    def loading(self, title):
        self.shell(interactive=False)
        self.text(title, 34, 45, 38)
        self.text("Model startup", 34, 96, 16, VIOLET)
        pygame.draw.circle(self.screen, VIOLET, (512, 235), 11, width=3)
        message = self.fonts[24].render("Loading local model…", True, INK)
        self.screen.blit(message, message.get_rect(center=(512, 280)))
        pygame.display.flip()

    def draw(self, song, index, state, ignored, flashes, judgement, complete=False):
        screen, frame, result = self.screen, state["frame"], state["result"]
        now = frame["now"]
        self.shell()
        self.text("Laya Rhythm", 32, 38, 38)
        self.text("Rhythm evaluation", 34, 94, 16, VIOLET)
        self.text(song.title, 34, 221, 24)
        self.text(f"{'Unseen' if index == 5 else f'{index} / 4'}   ·   {song.bpm} BPM", 35, 259, 16, MUTED)
        pygame.draw.rect(screen, (45, 39, 60), (35, 303, 190, 4), border_radius=2)
        pygame.draw.rect(screen, VIOLET, (35, 303, round(190 * min(1, now / song.duration_us)), 4), border_radius=2)

        for lane, key in enumerate(KEYS):
            x = LEFT + lane * LANE_WIDTH
            lit = flashes[lane] > now
            pygame.draw.rect(screen, (35, 23, 59) if lit else (19 + (lane % 2) * 3, 16, 30),
                             (x, TOP, LANE_WIDTH - 2, 500), border_radius=10)
            pygame.draw.rect(screen, VIOLET if lit else (35, 31, 52), (x + 8, LINE + 14, LANE_WIDTH - 18, 62),
                             border_radius=10)
            self.text(key, x + 44, LINE + 29, 24, INK if lit else MUTED)
        pygame.draw.line(screen, VIOLET, (LEFT - 5, LINE), (LEFT + 4 * LANE_WIDTH + 2, LINE), width=3)
        for note in frame["notes"]:
            lane = note["lane"]
            y = LINE - round((note["start_tick"] - now) * song.speeds[lane] / 1_000_000)
            if TOP + 17 <= y < LINE:
                x = LEFT + lane * LANE_WIDTH
                pygame.draw.rect(screen, INK, (x + 7, y - 15, LANE_WIDTH - 16, 31), border_radius=7)
                pygame.draw.line(screen, MARKER, (x + 19, y), (x + LANE_WIDTH - 19, y))

        judged = result["great"] + result["ok"] + result["miss"]
        pct = accuracy(result, ignored, song.count if complete else judged)
        self.text("Accuracy", 767, 60, 16, MUTED)
        self.text(f"{pct:.1%}" if judged else "–", 764, 80, 48)
        self.text("Score", 769, 176, 16, MUTED)
        self.text(f"{result['score']:,}", 767, 196, 38)
        for label, value, y in (("Great", result["great"], 298), ("OK", result["ok"], 331),
                                ("Miss", result["miss"], 364), ("Extra", ignored, 397)):
            self.text(label, 769, y, 16, MUTED)
            self.text(value, 879, y, 16)
        if complete:
            self.text("Passed" if pct > 0.9 else "Below 90%", 767, 473, 24, GOOD if pct > 0.9 else WARNING)
        elif judgement and now - judgement[1] < 190_000:
            self.text(judgement[0].upper(), 767, 473, 24, VIOLET)
        pygame.display.flip()

    def observe(self):
        rgb = pygame.surfarray.pixels3d(self.screen)
        try:
            return tuple(np.flatnonzero((rgb[LEFT + lane * LANE_WIDTH + LANE_WIDTH // 2, TOP:LINE] == MARKER)
                                        .all(axis=1)).tolist() for lane in range(4))
        finally:
            del rgb


@dataclass(frozen=True)
class Tile:
    token: int
    lane: int
    y: int
    first_y: int
    first_us: int
    at_us: int


def track_tiles(older, pixels, at_us, token):
    tracks = []
    for lane, rows in enumerate(pixels):
        positions = [y + TOP for y in rows]
        expected = []
        for tile in older:
            if tile.lane != lane:
                continue
            dt = tile.at_us - tile.first_us
            speed = (tile.y - tile.first_y) / dt if dt else 0.000475
            delta = at_us - tile.at_us
            for y in positions:
                gap = abs(y - tile.y - speed * delta)
                if gap <= 3 + 0.00016 * delta and y > tile.y:
                    expected.append((gap, y, tile.token, tile))
        used_y, used_tokens = set(), set()
        for _, y, _, tile in sorted(expected):
            if y not in used_y and tile.token not in used_tokens:
                tracks.append(Tile(tile.token, lane, y, tile.first_y, tile.first_us, at_us))
                used_y.add(y)
                used_tokens.add(tile.token)
        for y in positions:
            if y not in used_y:
                tracks.append(Tile(token, lane, y, y, at_us, at_us))
                token += 1
    return tracks, token
