"""Run the r2 policy on live framebuffer observations and record a continuous playlist."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
import queue
import secrets
import statistics
import subprocess
import threading
import time

import numpy as np
import pygame
from safetensors import safe_open
from safetensors.numpy import save_file

from evaluate_rhythm import ENGINE_REV, POSITION, choice, edited_choice, engine, hash_file, json_dump, json_load
from expanded_laya import ExpandedLaya, QWEN_HEAD, vision_server
from rhythm_live import CLOSE, HEIGHT, KEYS, LINE, WIDTH, Stage, Tile, accuracy, load_song, make_song, track_tiles


PRIORITY = "rhythm.schedule_priority.weight"
SONG_SEEDS = (3141, 5926, 5358, 9793)
PASS_ACCURACY = 0.90
SAMPLE_US = 58_000
LOOKAHEAD_US = 730_000
FPS = 24


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def install_readout(path, r2_sha256):
    with safe_open(path, framework="np") as data:
        if (data.metadata() or {}).get("base_readout_sha256") != r2_sha256:
            raise ValueError("Timing weights are bound to a different r2 readout")
        motion = data.get_tensor(POSITION)
        priority = data.get_tensor(PRIORITY)
    if motion.shape != (2,) or priority.shape != (2,) or not np.isfinite([motion, priority]).all():
        raise ValueError("Invalid live rhythm weights")
    assert crossing(Tile(1, 0, LINE - 100, LINE - 150, 0, 100_000), motion) == 300_000
    return motion, priority


def crossing(tile, weights):
    elapsed = tile.at_us - tile.first_us
    if not elapsed:
        return None
    projected = weights @ [tile.first_y, tile.y]
    speed = (projected - tile.y) / elapsed
    if 0.00030 <= speed <= 0.00065:
        return tile.at_us + round((LINE - tile.y) / speed)
    return None


def decide(agent, client, offers, start_us, priority):
    labels = {"wait": "Wait for another observation"}
    bias = [0.0]
    for tile, when in offers:
        elapsed = (tile.at_us - tile.first_us) / 1000
        labels[str(tile.token)] = (f"Schedule {KEYS[tile.lane]} tile, {LINE - tile.first_y} px away "
                                   f"{elapsed:.0f} ms ago, {LINE - tile.y} px away now")
        bias.append(float(priority @ [1.0, 1 - (when - start_us) / LOOKAHEAD_US]))
    prompt = ("Play this four-lane rhythm game. Pick one visible tile to schedule its key press "
              "for when it reaches the judgement line. All listed tiles are unscheduled. "
              "Prioritize tiles with the earliest expected arrival. Choose wait only if none is approaching.")
    t0 = time.perf_counter_ns()
    probs = choice(agent, client, prompt, labels)
    selected = edited_choice(probs, bias)
    return {"observe_us": start_us, "model_ms": (time.perf_counter_ns() - t0) / 1e6,
            "selected": selected, "r2_index": int(probs.argmax()), "prior_index": int(np.argmax(bias)),
            "options": list(labels.values()), "r2_probabilities": probs.tolist(), "residual_logits": bias,
            "token": offers[selected - 1][0].token if selected else None}


@contextmanager
def record_clip(path, wav):
    command = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "rawvideo", "-pixel_format", "rgb24",
               "-video_size", f"{WIDTH}x{HEIGHT}", "-framerate", str(FPS), "-i", "pipe:0", "-i", str(wav),
               "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-pix_fmt", "yuv420p",
               "-c:a", "aac", "-af", "apad", "-shortest", str(path)]
    frames = queue.Queue(maxsize=8)
    failures = []
    with subprocess.Popen(command, stdin=subprocess.PIPE, creationflags=subprocess.CREATE_NO_WINDOW) as process:
        def encode():
            last, at = None, 0
            try:
                for index, pixels in iter(frames.get, None):
                    while at < index:
                        process.stdin.write(last or pixels)
                        at += 1
                    process.stdin.write(pixels)
                    last, at = pixels, at + 1
            except OSError as exc:
                failures.append(exc)
            finally:
                process.stdin.close()

        writer = threading.Thread(target=encode, name="rhythm-video", daemon=True)
        writer.start()
        previous = -1

        def capture(screen, elapsed):
            nonlocal previous
            index = max(0, elapsed * FPS // 1_000_000)
            if index <= previous or frames.full():
                return
            frames.put_nowait((index, pygame.image.tobytes(screen, "RGB")))
            previous = index

        try:
            yield capture
        finally:
            if writer.is_alive():
                frames.put(None, timeout=10)
            writer.join(timeout=15)
            if writer.is_alive():
                process.kill()
                writer.join(timeout=5)
            if process.wait(timeout=15) or failures:
                raise RuntimeError(f"Video encoder failed for {path.name}")


def check_events():
    for event in pygame.event.get():
        if event.type == pygame.QUIT or (
            event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
        ) or (
            event.type == pygame.MOUSEBUTTONUP and event.button == 1 and CLOSE.collidepoint(event.pos)
        ):
            raise SystemExit(0)


def play_song(stage, index, song, bridge, agent, client, head, trace, clip):
    motion, priority = head
    decisions, steps, taps = [], [], []
    tracks, active = [], {}
    token, sample_us, ignored = 0, -SAMPLE_US, 0
    scheduled, queued = {}, set()
    last_flash = [0] * len(KEYS)
    judgement = None
    job = None
    clock = pygame.time.Clock()
    started_at = utc_now()
    audio_wall_start = time.perf_counter()
    recording = record_clip(clip, song.wav) if clip else nullcontext(None)
    with engine(bridge, song.chart) as step, ThreadPoolExecutor(max_workers=1) as worker, recording as capture:
        state = step(0)
        stage.draw(song, index, state, 0, last_flash, None)
        if capture:
            capture(stage.screen, 0)
        pygame.mixer.music.load(str(song.wav))
        pygame.mixer.music.set_volume(0.26)
        pygame.mixer.music.play()
        audio_wall_start = time.perf_counter()
        now = 0
        try:
            while True:
                check_events()
                ms = pygame.mixer.music.get_pos()
                if ms < 0 or not pygame.mixer.music.get_busy():
                    break
                if time.perf_counter() - audio_wall_start > song.duration_us / 1e6 + 0.5:
                    raise RuntimeError(f"Mixer did not finish {song.title}")
                now = max(now, ms * 1000)
                if job is not None and job.done():
                    item = job.result()
                    item["done_us"] = now
                    aimed = active.get(item["token"])
                    when = crossing(aimed, motion) if aimed is not None else None
                    if when is not None and when > now - 25_000:
                        scheduled[aimed.token] = (when, aimed.lane)
                        queued.add(aimed.token)
                        item["scheduled_us"] = when
                    decisions.append(item)
                    job = None

                due = sorted((when, lane, key) for key, (when, lane) in scheduled.items() if when <= now)
                for action in ([(lane + 1, key, when) for when, lane, key in due] or [(0, None, None)]):
                    press, key, aim = action
                    state = step(now, press)
                    steps.append([now, press, state["judges"]])
                    ignored += state["judges"].count("Ignored")
                    if state["judges"]:
                        judgement = (state["judges"][-1], now)
                    if press:
                        last_flash[press - 1] = now + 120_000
                        taps.append({"note_token": key, "lane": KEYS[press - 1], "target_us": aim,
                                     "actual_us": now, "judges": state["judges"]})
                        del scheduled[key]

                stage.draw(song, index, state, ignored, last_flash, judgement)
                if capture:
                    capture(stage.screen, now)
                    if index == 5 and 10 <= len(taps) <= 14 and not (trace / "preview.png").exists():
                        pygame.image.save(stage.screen, str(trace / "preview.png"))

                if now - sample_us >= SAMPLE_US:
                    tracks, token = track_tiles(tracks, stage.observe(), now, token)
                    active = {tile.token: tile for tile in tracks}
                    sample_us = now
                    offers = []
                    for tile in tracks:
                        eta = crossing(tile, motion)
                        if eta is None:
                            continue
                        if tile.token in scheduled and scheduled[tile.token][0] - now > 38_000 and eta > now:
                            scheduled[tile.token] = (eta, tile.lane)
                        if tile.token not in queued and 105_000 <= eta - now <= LOOKAHEAD_US:
                            offers.append((tile, eta))
                    if offers and job is None:
                        job = worker.submit(decide, agent, client, offers, sample_us, priority)
                clock.tick(144)
        finally:
            pygame.mixer.music.stop()
            pygame.mixer.music.unload()

        wall_s = time.perf_counter() - audio_wall_start
        if abs(wall_s - song.duration_us / 1e6) > 0.35 or now < song.duration_us - 130_000:
            raise RuntimeError(f"Mixer clock diverged on {song.title} ({wall_s:.2f}s, {now} us)")
        submitted = max(now, song.duration_us)
        state = step(submitted)
        steps.append([submitted, 0, state["judges"]])
        stage.draw(song, index, state, ignored, last_flash, judgement, complete=True)
        if capture:
            capture(stage.screen, submitted + 50_000)
            pygame.time.wait(570)
            capture(stage.screen, submitted + 580_000)
        if job is not None:
            unfinished = job.result()
            unfinished["done_us"] = None
            decisions.append(unfinished)

    with engine(bridge, song.chart) as replay:
        replay(0)
        for at, press, judges in steps:
            read = replay(at, press)
            if read["judges"] != judges:
                raise RuntimeError(f"Replay diverged on {song.title} at {at} us")
        if read["replay_hash"] != state["replay_hash"] or read["result"] != state["result"]:
            raise RuntimeError(f"Score differs on replay of {song.title}")
    result = state["result"]
    if result["great"] + result["ok"] + result["miss"] != song.count or len(taps) != sum(bool(st[1]) for st in steps):
        raise RuntimeError(f"Incomplete score ledger for {song.title}")
    pct = accuracy(result, ignored, song.count)
    summary = {"title": song.title, "bpm": song.bpm, "seed": song.seed, "notes": song.count,
               "great": result["great"], "ok": result["ok"], "miss": result["miss"], "extra": ignored,
               "score": result["score"], "strict_accuracy": pct, "passed": pct > PASS_ACCURACY,
               "model_calls": len(decisions), "model_p50_ms": statistics.median(x["model_ms"] for x in decisions),
               "choices_changed_from_timing_prior": sum(x["selected"] != x["prior_index"] for x in decisions),
               "started_utc": started_at, "ended_utc": utc_now(), "audio_wall_seconds": wall_s,
               "audio_clock_last_us": now, "replay_verified": True, "replay_hash": state["replay_hash"],
               "audio_sha256": hash_file(song.wav), "chart_sha256": hash_file(song.chart)}
    json_dump(trace / "trace.json", {"steps": steps, "taps": taps, "model": decisions})
    json_dump(trace / "result.json", summary)
    print(f"{song.title}: {pct:.2%} | {result['great']} Great, {result['ok']} OK, {result['miss']} Miss, "
          f"{ignored} extra | {len(decisions)} decisions", flush=True)
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("qualify", "final"))
    parser.add_argument("bridge", type=Path)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("runtime", type=Path)
    args = parser.parse_args()
    args.evidence.mkdir(parents=True, exist_ok=True)
    root = args.evidence.resolve()
    out = root / args.phase
    out.mkdir()
    train = args.phase == "qualify"
    bridge = args.bridge.resolve(strict=True)
    checkpoint = args.checkpoint.resolve(strict=True)
    base_hash = hash_file(checkpoint / "vision-qwen" / QWEN_HEAD)
    head_path = root / "live-timing.safetensors"
    if train and not head_path.exists():
        save_file({POSITION: np.array([-1, 2], dtype=np.float32), PRIORITY: np.array([5, 8], dtype=np.float32)},
                  head_path, metadata={"base_readout_sha256": base_hash, "training": "none", "input": "pixel history"})
    head = install_readout(head_path, base_hash)
    frozen = {"policy_sha256": hash_file(Path(__file__)), "game_sha256": hash_file(Path(__file__).with_name("rhythm_live.py")),
              "weights_sha256": hash_file(head_path), "base_readout_sha256": base_hash,
              "bridge_sha256": hash_file(bridge), "engine_revision": ENGINE_REV, "pygame_ce": pygame.version.ver,
              "audio_clock": "pygame.mixer.music.get_pos()", "threshold": PASS_ACCURACY}
    frozen_at = utc_now()
    clips = args.runtime.resolve(strict=True) / "clips"
    if not train:
        qualify = json_load(root / "qualify" / "result.json")
        if qualify["config"] != frozen or len(qualify["songs"]) != 4 or not all(s["passed"] for s in qualify["songs"]):
            raise ValueError("Final run requires four qualified charts with the same runtime and weights")
        clips.mkdir()
        json_dump(out / "freeze.json", {"frozen_utc": frozen_at, "config": frozen,
                                      "qualification_sha256": hash_file(root / "qualify" / "result.json")})

    pygame.mixer.pre_init(44100, -16, 2, 512)
    pygame.init()
    try:
        if pygame.mixer.get_init() is None:
            raise RuntimeError("A live audio output device is needed")
        stage = Stage()
        stage.loading("Laya Rhythm")
        print("Loading r2 in the local inference runtime", flush=True)
        results = []
        with vision_server(checkpoint, out) as client:
            agent = ExpandedLaya(checkpoint, client)
            choice(agent, client, "Warm up the rhythm controls.", {"wait": "Wait", "play": "Play"})
            for index in range(4 if train else 5):
                song_dir = out / f"song-{index + 1}"
                if train:
                    song = make_song(song_dir, index, SONG_SEEDS[index])
                elif index < 4:
                    song_dir.mkdir()
                    song = load_song(root / "qualify" / song_dir.name)
                    verified = qualify["songs"][index]
                    if hash_file(song.chart) != verified["chart_sha256"] or hash_file(song.wav) != verified["audio_sha256"]:
                        raise ValueError("Qualified song changed before the final playlist")
                else:
                    generated_at = utc_now()
                    song = make_song(song_dir, index, secrets.randbits(64))
                    json_dump(song_dir / "unseen.json", {"generated_utc": generated_at, "seed": song.seed,
                                                        "freeze_sha256": hash_file(out / "freeze.json"),
                                                        "four_previous_replay_hashes": [r["replay_hash"] for r in results]})
                clip = None if train else clips / f"song-{index + 1}.mp4"
                row = play_song(stage, index + 1, song, bridge, agent, client, head, song_dir, clip)
                results.append(row)
                if not row["passed"]:
                    break
        if not train:
            listed = clips / "playlist.txt"
            listed.write_text("".join(f"file song-{i}.mp4\n" for i in range(1, len(results) + 1)), encoding="ascii")
            subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-n", "-f", "concat", "-i", str(listed),
                            "-c", "copy", "-movflags", "+faststart", str(out / "demo.mp4")], check=True,
                           creationflags=subprocess.CREATE_NO_WINDOW)
        passed = len(results) == (4 if train else 5) and all(r["passed"] for r in results)
        json_dump(out / "result.json", {"config": frozen, "frozen_utc": frozen_at, "songs": results,
                                         "passed": passed, "completed_utc": utc_now()})
        if not passed:
            raise SystemExit(2)
    finally:
        pygame.quit()


if __name__ == "__main__":
    main()
