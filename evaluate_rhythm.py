"""Play and forecast on fixed local charts scored by the upstream rhythm-rs lane engine."""

import argparse
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import random
import statistics
import subprocess
import time
import wave

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import save_file

from expanded_laya import SYMBOLS, ExpandedLaya, normalize, vision_server


ENGINE_REV = "689d23d2fa46a2249cffa850099e252af88e7865"
TICK = 100_000
GREAT_WINDOW = 25_000
OK_WINDOW = 70_000
TRACKS = ((21, 500_000, 160), (44, 416_667, 220), (91, 357_143, 300))
ACTIONS = {"wait": "Wait without pressing", "left": "Tap the left lane", "right": "Tap the right lane"}
LANES = ("left", "right")
BINS = tuple(range(-30, 31, 10))
POSITION = "rhythm.position_forecast.weight"
ACTION = "rhythm.action_residual.weight"
FORECAST = "rhythm.distance_residual.weight"


def json_dump(path, value):
    content = json.dumps(value, indent=2, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as stream:
        stream.write(content)


def json_load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def make_chart(folder, seed, tempo):
    rng = random.Random(seed)
    cursor = 500_000 + seed * 1000
    objects = []
    for note_id in range(1, 17):
        lane = rng.randrange(2)
        objects.append({"id": note_id, "kind": "Tap", "start_tick": cursor, "end_tick": cursor,
                        "lane_or_region": {"Lane": lane}, "flags": 0, "required_hits": 1,
                        "slide_to": None, "branch_segment_id": None, "branch_route_id": 0})
        cursor += tempo * rng.choice((2, 2, 3, 4)) // 4
    title = f"Laya Rhythm {seed}"
    json_dump(folder / f"{seed}.json", {
        "metadata": {"title": title, "subtitle": "", "artist": "Procedural tones", "charter": "Laya",
                     "audio_path": f"{seed}.wav", "offset": 0, "difficulty_name": "Tap", "difficulty_level": 1},
        "tempo_map": [{"tick": 0, "micros_per_quarter": tempo}],
        "signatures": [{"tick": 0, "numerator": 4, "denominator": 4}],
        "lanes": [{"id": lane, "name": name, "role": "Generic"} for lane, name in enumerate(LANES)],
        "branch_segments": [], "objects": objects, "events": [],
    })
    rate = 16_000
    audio = np.zeros(rate * (cursor + 999_999) // 1_000_000, dtype="<i2")
    t = np.arange(rate // 12) / rate
    for note in objects:
        start = note["start_tick"] * rate // 1_000_000
        frequency = (392, 587)[note["lane_or_region"]["Lane"]]
        tone = 14_000 * np.sin(2 * np.pi * frequency * t) * np.exp(-48 * t)
        audio[start:start + len(t)] += tone.astype("<i2")
    with wave.open(str(folder / f"{seed}.wav"), "wb") as soundtrack:
        soundtrack.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        soundtrack.writeframes(audio.tobytes())


@contextmanager
def engine(exe, chart):
    with subprocess.Popen([str(exe), str(chart)], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as process:
        def step(now, action=0):
            process.stdin.write(json.dumps({"now": now, "lane": action - 1 if action else None}) + "\n")
            process.stdin.flush()
            line = process.stdout.readline()
            if not line:
                raise RuntimeError(f"Engine closed unexpectedly for {chart.name} at {now} us")
            return json.loads(line)

        try:
            yield step
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
    if process.returncode:
        raise RuntimeError(f"Engine returned {process.returncode} for {chart.name}")


def visible(state, speed):
    frame = state["frame"]
    notes = {}
    for note in frame["notes"]:
        distance = round((note["start_tick"] - frame["now"]) * speed / 1_000_000, 1)
        if -35 <= distance <= 100:
            notes[note["id"]] = (note["lane"], distance)
    return notes


def choice(agent, client, instructions, criteria):
    lines = "\n".join(f"{label}. {option}" for label, option in zip(SYMBOLS, criteria.values()))
    prompt = ("<|im_start|>user\nChoose the best answer. Reply with just the option label.\n"
              f"{instructions}\n{lines}<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    result = client.post("/embeddings", json={"input": prompt})
    result.raise_for_status()
    embedding = np.asarray(result.json()[0]["embedding"], dtype=np.float32).reshape(-1)
    logits = agent.qwen_readout[:len(criteria)] @ embedding
    return normalize(np.exp(logits - logits.max()))


def weights(path, base_hash):
    shapes = {POSITION: (1, 2), ACTION: (3, 3), FORECAST: (1,)}
    with safe_open(path, framework="pt") as data:
        metadata = data.metadata() or {}
        if (metadata.get("base_readout_sha256") != base_hash or metadata.get("observe_interval_us") != str(TICK)
                or metadata.get("forecast_horizon_us") != str(TICK)):
            raise ValueError("Rhythm readout and base policy or clock are incompatible")
        state = {name: data.get_tensor(name) for name in shapes}
    if any(state[name].shape != shape or not state[name].isfinite().all() for name, shape in shapes.items()):
        raise ValueError("Invalid rhythm readout tensors")
    return tuple(state[name].numpy() for name in shapes)


def edited_choice(base_probs, bias):
    # Adding to log probabilities is equivalent to adding to the original logits.
    return int(np.argmax(np.log(np.maximum(base_probs, 1e-30)) + bias))


def play(exe, chart, speed, agent, client, head):
    moves = []
    previous = {}
    end = max(note["start_tick"] for note in json_load(chart)["objects"]) + 300_000
    with engine(exe, chart) as step:
        state = step(0)
        for now in range(0, end, TICK):
            current = visible(state, speed)
            notes = [(note_id, lane, previous[note_id][1], x) for note_id, (lane, x) in current.items()
                     if note_id in previous]
            action, base_action, elapsed, prediction, p = 0, 0, None, None, None
            if notes:
                data = "\n".join(f"{LANES[lane]}: {older:+.1f} then {newer:+.1f} px"
                                 for _, lane, older, newer in notes)
                prompt = ("Play a two-lane rhythm game. Each observation is a signed distance to the hit line, "
                          "once at -100 ms and again now at 0 ms. Positive is ahead of the line. "
                          "Notes move at constant speed. A tap takes effect at +100 ms. "
                          "Tap the lane of the note that will be closest to the line if its distance at +100 ms "
                          "is at most half its movement in one tick. Otherwise wait.\n" + data)
                started = time.perf_counter_ns()
                p = choice(agent, client, prompt, ACTIONS)
                action = base_action = int(np.argmax(p))
                if head is not None:
                    position_weight, action_weight, _ = head
                    prediction = (np.asarray([row[2:] for row in notes]) @ position_weight.T).ravel().tolist()
                    margin = np.array([0.0, -4.0, -4.0])
                    for (_, lane, older, newer), forecast in zip(notes, prediction):
                        half_step = abs(newer - older) / 2
                        if half_step > 0:
                            margin[lane + 1] = max(margin[lane + 1], 1 - abs(forecast) / half_step)
                    action = edited_choice(p, action_weight @ margin)
                elapsed = (time.perf_counter_ns() - started) / 1e6
            state = step(now + TICK, action)
            moves.append({"observe_us": now, "press_us": now + TICK, "notes": notes, "forecast_px": prediction,
                          "r2_probs": None if p is None else p.tolist(), "action": action,
                          "r2_action": base_action, "inference_ms": elapsed, "judges": state["judges"],
                          "score": state["frame"]["score"], "replay_hash": state["replay_hash"]})
            previous = current
    with engine(exe, chart) as replay:
        replay(0)
        for move in moves:
            frame = replay(move["press_us"], move["action"])
            if (frame["frame"]["score"], frame["replay_hash"], frame["judges"]) != (
                    move["score"], move["replay_hash"], move["judges"]):
                raise RuntimeError(f"Replay diverged for {chart.name} at {move['press_us']} us")
    durations = [row["inference_ms"] for row in moves if row["inference_ms"] is not None]
    result = state["result"] | {"replay_verified": True, "replay_hash": state["replay_hash"],
                               "model_calls": len(durations), "virtual_ticks": len(moves),
                               "p50_ms": statistics.median(durations), "p95_ms": float(np.percentile(durations, 95)),
                               "within_budget": sum(ms <= TICK / 1000 for ms in durations),
                               "taps": sum(row["action"] > 0 for row in moves),
                               "ignored": sum(row["judges"].count("Ignored") for row in moves),
                               "action_changes": sum(row["action"] != row["r2_action"] for row in moves)}
    if sum(result[key] for key in ("great", "ok", "miss")) != len(json_load(chart)["objects"]):
        raise RuntimeError(f"Engine did not judge the whole chart {chart.name}")
    return result, moves


def forecast_probes(exe, chart, speed, agent, client):
    schedule = []
    for note in json_load(chart)["objects"]:
        note_id = note["id"]
        now = (note["start_tick"] // TICK - note_id % 2) * TICK
        schedule.append((note_id, now))
    times = sorted({time_us for _, now in schedule for time_us in (now - TICK, now, now + TICK)})
    with engine(exe, chart) as step:
        frames = {time_us: visible(step(time_us), speed) for time_us in times}
    cases = []
    for note_id, now in schedule:
        old, current, actual = (frames[t][note_id][1] for t in (now - TICK, now, now + TICK))
        options = {str(x): f"{x:+} px" for x in BINS}
        prompt = ("Predict a rhythm note's signed distance to the hit line at +100 ms. "
                  "The note moves linearly. The measured distances at -100 ms and 0 ms are "
                  f"{old:+.1f} px and {current:+.1f} px. Select the closest listed distance at +100 ms.")
        p = choice(agent, client, prompt, options)
        cases.append({"chart": chart.stem, "note_id": note_id, "observe_us": now, "target_us": now + TICK,
                      "observed_px": [old, current], "target_px": actual, "r2_probs": p.tolist()})
    return cases


def forecast_report(cases, head):
    position, _, distance_weight = head
    bins = np.array(BINS)
    for row in cases:
        p = np.array(row["r2_probs"])
        raw = float((position @ row["observed_px"])[0])
        row["linear_px"] = raw
        row["hold_px"] = row["observed_px"][1]
        row["r2_bin"] = BINS[int(np.argmax(p))]
        row["edited_bin"] = BINS[edited_choice(p, -distance_weight * abs(bins - raw))]
        row["hold_bin"] = BINS[edited_choice(p, -distance_weight * abs(bins - row["hold_px"]))]
    metrics = {}
    for key in ("r2_bin", "edited_bin", "hold_bin", "hold_px", "linear_px"):
        errors = [abs(row[key] - row["target_px"]) for row in cases]
        metrics[key] = {"mae_px": statistics.mean(errors)}
        if key.endswith("_bin"):
            metrics[key]["nearest_option_correct"] = sum(
                bool(error <= min(abs(bins - row["target_px"])) + 1e-8) for row, error in zip(cases, errors))
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("baseline", "edited"))
    parser.add_argument("bridge", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("evidence", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    out = args.evidence / args.phase
    charts = args.evidence / "charts"
    tensor_path = args.evidence / "rhythm-readout.safetensors"
    checkpoint = args.checkpoint.resolve(strict=True)
    bridge = args.bridge.resolve(strict=True)
    baseline = args.phase == "baseline"
    if baseline:
        charts.mkdir()
        for seed, tempo, _ in TRACKS:
            make_chart(charts, seed, tempo)
            with engine(bridge, charts / f"{seed}.json") as step:
                assert step(0)["frame"]["score"] == 0
    hashes = {path.name: hash_file(path) for path in sorted(charts.iterdir())}
    provenance = {"checkpoint": str(checkpoint), "engine_revision": ENGINE_REV,
                  "checkpoint_provenance_sha256": hash_file(checkpoint / "provenance.json"),
                  "r2_readout_sha256": hash_file(checkpoint / "vision-qwen" / "decision-head.safetensors"),
                  "bridge_sha256": hash_file(bridge), "chart_and_audio_sha256": hashes,
                  "observe_interval_us": TICK, "press_lag_us": TICK,
                  "great_window_us": GREAT_WINDOW, "ok_window_us": OK_WINDOW}
    out.mkdir()
    head = None
    if not baseline:
        prior = json_load(args.evidence / "baseline" / "result.json")
        if prior["provenance"] != provenance:
            raise ValueError("Expected inputs identical to the baseline")
        base_hash = provenance["r2_readout_sha256"]
        if not tensor_path.exists():
            # The note geometry fixes the extrapolator. The other gains set logit units.
            save_file({POSITION: torch.tensor([[-1.0, 2.0]]), ACTION: 6 * torch.eye(3), FORECAST: torch.ones(1)},
                      str(tensor_path), metadata={"base": "laya-vision-fast-r2", "training": "none",
                                                  "observe_interval_us": str(TICK), "forecast_horizon_us": str(TICK),
                                                  "base_readout_sha256": base_hash})
        head = weights(tensor_path, base_hash)
        assert np.allclose(head[0] @ [40.0, 20.0], [0.0])
    cases = []
    results = {}
    with vision_server(checkpoint, out) as client:
        agent = ExpandedLaya(checkpoint, client)
        choice(agent, client, "Warm-up. Pick wait.", ACTIONS)
        for seed, _, speed in TRACKS:
            chart = charts / f"{seed}.json"
            result, moves = play(bridge, chart, speed, agent, client, head)
            results[str(seed)] = result | {"scroll_px_per_s": speed}
            json_dump(out / f"moves-{seed}.json", moves)
            print(json.dumps({"phase": args.phase, "seed": seed, **result}), flush=True)
            if baseline:
                cases.extend(forecast_probes(bridge, chart, speed, agent, client))
    if baseline:
        json_dump(out / "forecast.json", cases)
        metrics = {"r2_bin": {"mae_px": statistics.mean(
            abs(BINS[int(np.argmax(row["r2_probs"]))] - row["target_px"]) for row in cases)}}
    else:
        cases = json_load(args.evidence / "baseline" / "forecast.json")
        metrics = forecast_report(cases, head)
        json_dump(out / "forecast.json", cases)
    json_dump(out / "result.json", {"provenance": provenance, "charts": results,
                                     "forecast_cases": len(cases), "forecast_metrics": metrics,
                                     "tensor_sha256": None if baseline else hash_file(tensor_path)})


if __name__ == "__main__":
    main()
