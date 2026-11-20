"""Run Laya in visible native arcade sessions and save the actual rendered frames."""

import argparse
from contextlib import contextmanager
from pathlib import Path
import json
import statistics
import subprocess
import time
import wave

import numpy as np
import pygame

from evaluate_rhythm import choice, hash_file, json_dump
from expanded_laya import ExpandedLaya, QWEN_HEAD, vision_server
from play_rhythm_live import check_events, install_readout, record_clip
from rhythm_live import INK, MUTED, VIOLET, Stage


ROOT = Path(__file__).resolve().parent
BREAKOUT_REV = "61e697085f3106aee27a7bb96be4c2d6a986ec7d"
BREAKOUT_SEED = 1


@contextmanager
def breakout_engine(directory):
    command = ["node", str(ROOT / "breakout_live_bridge.mjs"), str(directory)]
    with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8", creationflags=subprocess.CREATE_NO_WINDOW) as server:
        def step(**request):
            server.stdin.write(json.dumps(request) + "\n")
            server.stdin.flush()
            reply = server.stdout.readline()
            if not reply:
                raise RuntimeError("Breakout engine stopped")
            return json.loads(reply)

        try:
            yield step
        finally:
            server.stdin.close()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait(timeout=5)
    if server.returncode:
        raise RuntimeError(f"Breakout engine exited with {server.returncode}")


class ArcadeStage(Stage):
    def __init__(self, capture):
        super().__init__()
        self.capture = capture
        self.started = time.perf_counter_ns()

    def panel(self, name, context, move, status):
        self.screen.fill((8, 7, 12))
        pygame.display.set_caption(f"Laya Arcade · {name}")
        self.text(name, 34, 51, 38)
        self.text("Laya r2 · Live", 36, 105, 16, VIOLET)
        for index, line in enumerate(context):
            self.text(line, 36, 235 + 26 * index, 16, MUTED)
        self.text(move, 36, 348, 24)
        self.text(status, 36, 401, 16, VIOLET)
        self.text("Esc to close", 36, 515, 14, MUTED)

    def metric(self, label, value, y):
        self.text(label, 770, y, 16, MUTED)
        self.text(value, 767, y + 19, 38)

    def present(self):
        check_events()
        pygame.display.flip()
        self.capture(self.screen, (time.perf_counter_ns() - self.started) // 1000)


def show_breakout(stage, frame, projected, move="Ready"):
    state = frame["state"]
    stage.panel("Breakout", ("TypeSafe Arcade", "Seed 1 · 240 decisions"), move,
                {None: "", "limit": "Reached frame limit", "cleared": "Board cleared",
                 "out of lives": "Out of lives"}[state["ended"]])
    tile, left, top = 33, 320, 68
    screen = stage.screen
    pygame.draw.rect(screen, (20, 17, 31), (left - 9, top - 9, 381, 447), border_radius=14)
    for cell in state["bricks"]:
        x, y = map(int, cell.split(","))
        color = ((247, 185, 104), (205, 156, 240), (131, 109, 237))[y - 1]
        pygame.draw.rect(screen, color, (left + x * tile + 2, top + y * tile + 4, tile - 4, tile - 8),
                         border_radius=4)
    pygame.draw.rect(screen, INK, (left + state["paddle"] * tile + 2, top + 12 * tile + 9,
                                 3 * tile - 4, 13), border_radius=6)
    if projected is not None:
        x, y = projected
        pygame.draw.circle(screen, VIOLET, (left + x * tile + tile // 2, top + y * tile + tile // 2), 9, 2)
    ball = state["ball"]
    pygame.draw.circle(screen, INK, (left + ball["x"] * tile + tile // 2, top + ball["y"] * tile + tile // 2), 10)
    stage.metric("Bricks", str(state["cleared"]), 72)
    stage.metric("Lives", str(state["lives"]), 182)
    stage.metric("Decision", f'{state["tick"]} / 240', 292)
    stage.text("○  Next-frame estimate", 772, 460, 14, MUTED)
    stage.present()


def ball_projection(previous, state, motion):
    if previous is None or state["lives"] != previous["lives"]:
        return None
    ball, earlier = state["ball"], previous["ball"]
    if (ball["x"] - earlier["x"], ball["y"] - earlier["y"]) != (ball["dx"], ball["dy"]):
        return None
    xy = motion @ np.array([[earlier["x"], earlier["y"]], [ball["x"], ball["y"]]])
    x, y = (int(round(value)) for value in xy)
    return (x, y) if 0 <= x < 11 and 0 <= y < 12 else None


def play_breakout(stage, directory, agent, client, motion):
    moves = []
    previous = None
    with breakout_engine(directory) as step:
        frame = step(seed=BREAKOUT_SEED)
        show_breakout(stage, frame, None)
        while frame["status"] is None:
            state = frame["state"]
            forecast = ball_projection(previous, state, motion)
            payload = frame["payload"]
            case = payload["state"].copy()
            question = payload["questions"]["action"]
            if forecast is not None:
                case["linear_estimate_next_frame_without_collision"] = forecast
            message = f"{question['instructions']}\n{json.dumps(case, separators=(',', ':'))}"
            started = time.perf_counter_ns()
            p = choice(agent, client, message, question["criteria"])
            ms = (time.perf_counter_ns() - started) / 1e6
            move = list(question["criteria"])[int(p.argmax())]
            previous, frame = state, step(action=move)
            moves.append({"action": move, "model_ms": ms, "probs": p.tolist(), "forecast_next_xy": forecast,
                          "legal": list(question["criteria"]), "actual": frame["state"]})
            show_breakout(stage, frame, ball_projection(previous, frame["state"], motion),
                          {"left": "Move left", "stay": "Stay", "right": "Move right"}[move])
            if len(moves) % 60 == 0:
                print(f"Breakout {len(moves)}/240: {frame['state']['cleared']} bricks", flush=True)

        step(seed=BREAKOUT_SEED)
        for move in moves:
            if step(action=move["action"])["state"] != move["actual"]:
                raise RuntimeError("Breakout replay diverged")
    result = frame["state"]
    summary = {"game": "Breakout", "engine_commit": BREAKOUT_REV, "seed": BREAKOUT_SEED,
               "frame_cap": 240, "frames": result["tick"], "bricks": result["cleared"], "lives": result["lives"],
               "end_reason": frame["status"], "model_choices": len(moves),
               "forecast_inputs": sum(move["forecast_next_xy"] is not None for move in moves),
               "p50_model_ms": statistics.median(move["model_ms"] for move in moves),
               "replay_verified": True}
    return summary, moves


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("game", choices=("breakout", "blocks"))
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("timing", type=Path)
    parser.add_argument("runtime", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    out = args.output.resolve()
    out.mkdir(parents=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    timing = args.timing.resolve(strict=True)
    base_hash = hash_file(checkpoint / "vision-qwen" / QWEN_HEAD)
    motion, _ = install_readout(timing, base_hash)
    silent = args.runtime.resolve(strict=True) / "capture.wav"
    if not silent.exists():
        with wave.open(str(silent), "wb") as stream:
            stream.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
            stream.writeframes(bytes(8000))
    pygame.display.init()
    pygame.font.init()
    try:
        with vision_server(checkpoint, out) as client:
            agent = ExpandedLaya(checkpoint, client)
            choice(agent, client, "Warm up the arcade controls.", {"a": "Left", "b": "Right"})
            with record_clip(out / "demo.mp4", silent) as capture:
                stage = ArcadeStage(capture)
                if args.game == "breakout":
                    summary, moves = play_breakout(stage, args.runtime / "arcade", agent, client, motion)
                else:
                    from arcade_blocks import play_blocks

                    summary, moves = play_blocks(stage, agent, client, motion)
                pygame.image.save(stage.screen, str(out / "final.png"))
                pygame.time.wait(700)
                stage.present()
        summary.update({"r2_readout_sha256": base_hash, "live_timing_sha256": hash_file(timing), "training": False})
        json_dump(out / "moves.json", moves)
        json_dump(out / "result.json", summary)
        print(json.dumps(summary), flush=True)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
