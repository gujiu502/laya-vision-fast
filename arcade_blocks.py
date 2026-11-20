"""Expose legal falling-block moves and their outcomes to the Laya readout."""

from concurrent.futures import ThreadPoolExecutor
from copy import copy
import hashlib
from importlib.metadata import version
import random
import statistics
import time

import numpy as np
import pygame
from tetris import BaseGame, Move, MoveKind

from evaluate_rhythm import choice
from rhythm_live import INK, MUTED


SEED, GOAL, MAX_PIECES = 731, 40, 120
COLORS = ((21, 19, 32), (97, 204, 222), (105, 139, 246), (248, 169, 94),
          (246, 208, 111), (120, 209, 163), (184, 133, 245), (238, 123, 151), (42, 35, 64))
COMMANDS = {"fall": (MoveKind.SOFT_DROP, "x"), "rotate": (MoveKind.ROTATE, "r"),
            "shift": (MoveKind.DRAG, "y"), "drop": (MoveKind.HARD_DROP, "x")}


def send(game, action, amount):
    kind, field = COMMANDS[action]
    game.push(Move(kind=kind, auto=True, **{field: amount}))


def clone_position(game):
    clone = BaseGame(board=game.board.copy(), queue=[game.piece.type, *game.queue], seed=0, level=game.level)
    clone.piece = copy(game.piece)
    return clone


def placements(game):
    offers = []
    seen = set()
    for turns in (0, 1, -1, 2):
        rotated = clone_position(game)
        if turns:
            send(rotated, "rotate", turns)
        for dx in range(-game.width + 1, game.width):
            trial = clone_position(rotated)
            if dx:
                send(trial, "shift", dx)
            if trial.piece.y != rotated.piece.y + dx or trial.rs.overlaps(trial.piece):
                continue
            left = trial.piece.y + min(y for _, y in trial.piece.minos)
            send(trial, "drop", 0)
            board = np.asarray(trial.board)[-game.height:] != 0
            lines = len(trial.delta.clears)
            key = (board.tobytes(), lines, trial.lost)
            if key in seen:
                continue
            seen.add(key)
            height = np.where(board.any(axis=0), game.height - board.argmax(axis=0), 0)
            holes = int((np.maximum.accumulate(board, axis=0) & ~board).sum())
            offers.append({"turns": turns, "shift": dx, "column": left + 1, "lines": lines,
                           "holes": holes, "height": int(height.max()), "roughness": int(abs(np.diff(height)).sum()),
                           "lost": trial.lost, "occupancy_sha256": hashlib.sha256(board.tobytes()).hexdigest()})
    return offers


def board_digest(game):
    return hashlib.sha256(np.asarray(game.board).tobytes()).hexdigest()


def describe(game, predicted):
    locked = np.asarray(game.board)[-game.height:] != 0
    rows = ["".join("#" if cell else "." for cell in row) for row in locked]
    top = next((index for index, row in enumerate(rows) if "#" in row), len(rows) - 1)
    grid = "\n".join(rows[max(0, top - 1):])
    return ("Choose one legal placement in a falling-block game. Protect the board against topping out. "
            "A hole is an empty cell below a block. Minimize holes in the resulting board. "
            "Prefer clearing rows, then a low and flat stack, while leaving room for the next piece. "
            "Option facts describe the board after the offered piece locks. Choose the option label.\n"
            f"Current piece {game.piece.type.name}, next piece {game.queue[0].name}. "
            f"Forecast active row when the move can execute: {predicted}.\n"
            "Locked board, bottom line is bottom of the well\n" + grid)


def pick(agent, client, prompt, offers):
    labels = {str(i): f"col {o['column']}, turn {o['turns']}, clear {o['lines']}, holes {o['holes']}, "
                      f"height {o['height']}, unevenness {o['roughness']}, top-out {int(o['lost'])}"
              for i, o in enumerate(offers)}
    if len(offers) == 1:
        return [1.0], 0.0
    started = time.perf_counter_ns()
    probs = choice(agent, client, prompt, labels)
    return probs.tolist(), (time.perf_counter_ns() - started) / 1e6


def show_blocks(stage, game, count, message, predicted=None, ended=""):
    stage.panel("Tetris", ("python-tetris", f"Low speed · Seed {SEED}", f"Target {GOAL} rows"), message, ended)
    if predicted is not None:
        stage.text(f"Projected row   {predicted}", 36, 451, 16, MUTED)
    left, top, cell = 392, 42, 24
    screen = stage.screen
    pygame.draw.rect(screen, (29, 24, 46), (left - 8, top - 8, 256, 496), border_radius=14)
    board = np.asarray(game.board[-game.height:]) if game.lost else np.asarray(game.playfield)
    for y, row in enumerate(board):
        for x, value in enumerate(row):
            rect = (left + x * cell, top + y * cell, cell - 2, cell - 2)
            pygame.draw.rect(screen, COLORS[int(value)], rect, border_radius=3)
    stage.metric("Lines", str(game.scorer.line_clears), 72)
    stage.metric("Pieces", str(count), 174)
    stage.metric("Score", str(game.score), 276)
    stage.text("Next piece", 770, 407, 16, MUTED)
    next_piece = game.rs.spawn(game.queue[0])
    for y, x in next_piece.minos:
        pygame.draw.rect(screen, COLORS[int(next_piece.type)], (772 + 21 * x, 445 + 21 * y, 19, 19), border_radius=4)
    stage.present()


def play_blocks(stage, agent, client, motion):
    game = BaseGame(seed=SEED)
    rng = random.Random(SEED)
    moves, count = [], 0
    show_blocks(stage, game, count, "Ready")
    with ThreadPoolExecutor(max_workers=1) as executor:
        while game.playing and game.scorer.line_clears < GOAL and count < MAX_PIECES:
            commands = []

            def key(action, steps):
                send(game, action, steps)
                commands.append([action, steps])

            name = game.piece.type.name
            prior_row = game.piece.x
            pygame.time.wait(115)
            key("fall", 1)
            # Use two observed rows to prepare the placement for the next gravity step.
            current_row = game.piece.x
            target_row = int(round(motion @ [prior_row, current_row]))
            projected = clone_position(game)
            send(projected, "fall", max(0, target_row - projected.piece.x))
            ahead = projected.piece.x - game.height + 1
            show_blocks(stage, game, count, f"Observe {name}", ahead)
            offers = placements(projected)
            if not offers:
                raise RuntimeError("No legal placement during a live game")
            rng.shuffle(offers)
            job = executor.submit(pick, agent, client, describe(game, ahead), offers)
            # shortcut: the low-speed test grants one gravity step during inference, upgrade for a full speed ladder.
            pygame.time.wait(145)
            key("fall", 1)
            if game.piece.x != projected.piece.x:
                raise RuntimeError("Projected placement frame disagrees with the real gravity step")
            show_blocks(stage, game, count, f"Choose {name} landing", ahead)
            while not job.done():
                pygame.time.wait(20)
                stage.present()
            probs, elapsed = job.result()
            selected = int(np.argmax(probs))
            move = offers[selected]
            label = f"{name}  →  column {move['column']}"
            if move["turns"]:
                key("rotate", move["turns"])
                show_blocks(stage, game, count, label, ahead)
                pygame.time.wait(48)
            dx = move["shift"]
            for _ in range(abs(dx)):
                key("shift", 1 if dx > 0 else -1)
                show_blocks(stage, game, count, label, ahead)
                pygame.time.wait(36)
            key("drop", 0)
            count += 1
            applied = np.asarray(game.board)[-game.height:] != 0
            if (hashlib.sha256(applied.tobytes()).hexdigest() != move["occupancy_sha256"]
                    or len(game.delta.clears) != move["lines"] or game.lost != move["lost"]):
                raise RuntimeError("Chosen legal outcome disagrees with the live engine")
            state = {"board_sha256": board_digest(game), "lines": game.scorer.line_clears,
                     "score": game.score, "lost": game.lost}
            moves.append({"piece": name, "observed_rows": [prior_row, current_row],
                          "forecast_row": target_row, "commands": commands, "options": offers, "choice": selected,
                          "probabilities": probs, "model_ms": elapsed, "actual": state})
            show_blocks(stage, game, count, label, ahead)
            pygame.time.wait(95)
            if count % 10 == 0:
                print(f"Tetris {count} pieces: {game.scorer.line_clears} lines", flush=True)

    replay = BaseGame(seed=SEED)
    for turn in moves:
        for command in turn["commands"]:
            send(replay, *command)
        if (board_digest(replay), replay.scorer.line_clears, replay.score, replay.lost) != tuple(turn["actual"].values()):
            raise RuntimeError("Tetris replay diverged")
    ended = "40 rows cleared" if game.scorer.line_clears >= GOAL else "Top out" if game.lost else "Piece limit"
    show_blocks(stage, game, count, "Run complete", ended=ended)
    decisions = [turn["model_ms"] for turn in moves if len(turn["options"]) > 1]
    return {"game": "Tetris", "engine": f"python-tetris {version('tetris')}", "seed": SEED,
            "goal_lines": GOAL, "piece_cap": MAX_PIECES, "pieces": count, "lines": game.scorer.line_clears,
            "score": game.score, "end_reason": ended, "model_choices": len(decisions),
            "p50_model_ms": statistics.median(decisions) if decisions else None, "replay_verified": True}, moves
