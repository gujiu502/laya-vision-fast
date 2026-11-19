"""A local typed-decision checkpoint with pretrained visual tensors and explicit fusion weights."""

import base64
from contextlib import contextmanager
from io import BytesIO
import json
import math
import os
from pathlib import Path
import re
import secrets
import socket
import string
import subprocess
import time

import httpx
import numpy as np
from PIL import Image
from safetensors import safe_open
from safetensors.torch import load_file
import torch

from compact_weights import load_model
from native_ocr import LANGUAGES, TesseractReader


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "models" / "laya-vision-expanded"
LLAMA = ROOT / ".runtime" / "llama-b12503" / "llama-server.exe"
TESSERACT = Path(os.environ.get("TESSERACT_PATH", "C:/Program Files/Tesseract-OCR/tesseract.exe"))
SYMBOLS = string.ascii_uppercase + string.digits + string.ascii_lowercase
QWEN_HEAD = "decision-head.safetensors"
FUSION = "decision.branch_weights"
COUNT_READOUT = "decoder.count_readout"
COUNT_DETAIL = "decoder.count_high_detail"
COUNT_SIDE = "decoder.count_image_side"
SKIP_CERTAIN_BASE = "decision.skip_certain_base"
OCR_ENABLED = "decoder.ocr_enabled"
OCR_NATIVE = "decoder.ocr_native"
SENTIMENT_CUDA = "runtime.sentiment_cuda"
COUNT_WORDS = dict(zip("zero one two three four five six seven eight nine ten".split(), range(11)))


def options(question):
    kind = question["type"]
    criteria = question.get("criteria")
    if kind == "noul":
        defaults = {"false": "No", "true": "Yes"}
        return list(defaults), [str((criteria or {}).get(k, v)) for k, v in defaults.items()]
    if kind == "score":
        return [str(i) for i in range(len(criteria))], list(criteria)
    if kind == "choice":
        if isinstance(criteria, dict):
            return list(criteria), [str(v or k) for k, v in criteria.items()]
        return list(criteria), list(criteria)
    raise ValueError(f"Unsupported typed question: {kind}")


def as_probs(question, answer):
    if question["type"] == "noul":
        p = float(answer["noul"])
        return np.array([1 - p, p])
    keys, _ = options(question)
    return normalize([answer["probabilities"][key] for key in keys])


def normalize(values):
    p = np.array(values, dtype=np.float64)
    if p.ndim != 1 or not np.isfinite(p).all() or (p < 0).any() or p.sum() <= 0:
        raise ValueError("Invalid vector of option probabilities")
    return p / p.sum()


# Entropy-confidence convention from the Apache-2.0 Laya Vision runtime.
def confidence_from_probs(p, k):
    if k < 2:
        return 1.0
    entropy = -(p[:k] * np.log(np.clip(p[:k], 1e-12, 1.0))).sum()
    return float(np.clip(1.0 - entropy / math.log(k), 0.0, 1.0))


def answer_from_probs(question, p):
    keys, descriptions = options(question)
    if len(keys) != len(p):
        raise ValueError("Option probability count does not match the question")
    kind = question["type"]
    if kind == "noul":
        return {"type": kind, "noul": float(p[1]), "confidence": float(p.max())}
    answer = {"type": kind, "probabilities": dict(zip(keys, map(float, p))),
              "confidence": float(confidence_from_probs(p, len(keys)))}
    if kind == "choice":
        answer["choice"] = keys[int(p.argmax())]
    else:
        answer["score"] = float(p @ np.arange(len(keys)))
        answer["legend"] = dict(zip(keys, descriptions))
    return answer


def fuse(laya_probs, visual_probs, weights):
    if len(laya_probs) != len(visual_probs):
        raise ValueError("Branch option counts differ")
    return normalize(weights @ np.stack((laya_probs, visual_probs)))


def visual_winner_is_fixed(visual_probs, weights):
    runner_up, winner = np.partition(visual_probs, -2)[-2:]
    # Even if Laya assigns all its mass to the runner-up, the winner stays ahead.
    return weights[1] * (winner - runner_up) > weights[0] + 1e-12


def is_label_matching(question, descriptions):
    return (question["type"] == "choice" and len(descriptions) >= 6
            and all(len(text.split()) <= 7 for text in descriptions))


@contextmanager
def vision_server(checkpoint, evidence):
    qwen = checkpoint / "vision-qwen"
    model, projector = qwen / "model.gguf", qwen / "mmproj.gguf"
    if not model.is_file():
        model = qwen / "Qwen3.5-9B-Q4_K_M.gguf"
    if not projector.is_file():
        projector = qwen / "mmproj-F16.gguf"
    log_path = evidence / "llama-server.log"
    with socket.socket() as claim:
        claim.bind(("127.0.0.1", 0))
        port = claim.getsockname()[1]
    args = [str(LLAMA), "-m", str(model), "--mmproj", str(projector),
            "--host", "127.0.0.1", "--port", str(port),
            "--device", "Vulkan0", "-ngl", "99", "-c", "3072", "-np", "1", "-t", "8",
            "--cache-ram", "0", "--image-max-tokens", "1152", "--no-webui"]
    if (qwen / QWEN_HEAD).is_file():
        args.extend(["--embeddings", "--pooling", "last", "--embd-normalize", "-1"])
    token = secrets.token_hex(24)
    env = dict(os.environ, LLAMA_MEDIA_MARKER="<__media__>", LLAMA_API_KEY=token)
    with log_path.open("x", encoding="utf-8") as log:
        proc = subprocess.Popen(args, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0), env=env)
        try:
            headers = {"Authorization": f"Bearer {token}"}
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", headers=headers,
                              trust_env=False, timeout=90.0) as client:
                deadline = time.monotonic() + 180
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        raise RuntimeError(f"Vision runtime exited with {proc.returncode}. See {log_path}")
                    try:
                        response = client.get("/health", timeout=2)
                        if response.status_code == 200:
                            break
                    except httpx.TransportError:
                        pass
                    time.sleep(0.75)
                else:
                    raise TimeoutError(f"Vision runtime did not load. See {log_path}")
                yield client
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=15)


def qwen_payload(image, question, descriptions, direct=False):
    symbols = tuple(SYMBOLS[:len(descriptions)])
    if len(descriptions) != len(symbols) or len(symbols) < 2:
        raise ValueError("The visual decoder requires 2 to 62 options")
    criteria = question.get("criteria")
    if question["type"] == "choice" and isinstance(criteria, dict):
        descriptions = [f"{k}: {v}" if v else k for k, v in criteria.items()]
    lines = "\n".join(f"{symbol}. {text}" for symbol, text in zip(symbols, descriptions))
    task = "Choose the best answer using the image. Reply with just the option label."
    if direct and question["type"] == "noul" and not criteria:
        symbols, task, lines = ("No", "Yes"), "Use the image. Reply with exactly Yes or No.", ""
    elif direct and question["type"] == "choice" and isinstance(criteria, dict):
        keys = tuple(criteria)
        if all(re.fullmatch(r"[a-z]+", key) for key in keys) and all(len(key) <= 10 for key in keys):
            symbols, task = keys, "Use the image. Reply with just the option name."
            lines = "\n".join(descriptions)
    elif direct and question["type"] == "score":
        words = [re.fullmatch(r"exactly ([a-z]+)", text.casefold()) for text in descriptions]
        if all(m is not None and m[1] in COUNT_WORDS for m in words):
            levels = [str(COUNT_WORDS[m[1]]) for m in words]
            initials = tuple(n[0] for n in levels)
            if len(set(initials)) == len(levels):
                symbols = initials
                task = "Count the objects in the image that the question asks about. Reply with the exact number."
                lines = "Allowed counts: " + ", ".join(levels)
    media = base64.b64encode(image).decode("ascii")
    prompt = ("<|im_start|>user\n<__media__>\n"
              f"{task}\n"
              f"{question['instructions']}\n{lines}<|im_end|>\n"
              "<|im_start|>assistant\n<think>\n\n</think>\n\n")
    grammar = "root ::= " + " | ".join(json.dumps(symbol) for symbol in symbols)
    return symbols, {
        "prompt": {"prompt_string": prompt, "multimodal_data": [media]},
        "grammar": grammar,
        # A common logit offset keeps every allowed symbol in the returned top-k.
        "logit_bias": [[symbol, 100] for symbol in symbols],
        "n_predict": 1,
        "n_probs": len(symbols),
        "post_sampling_probs": True,
        "samplers": ["temperature"],
        "temperature": 1,
        "seed": 19,
        "cache_prompt": False,
    }


def qwen_probs(client, image, question, descriptions, direct=False, think=False, readout=None):
    symbols, payload = qwen_payload(image, question, descriptions, direct=direct)
    if readout is not None:
        if think:
            raise ValueError("The pruned Qwen readout supports one-token decisions")
        response = client.post("/embeddings", json={"input": payload["prompt"]})
        response.raise_for_status()
        features = np.asarray(response.json()[0]["embedding"], dtype=np.float32).reshape(-1)
        logits = readout[[SYMBOLS.index(symbol) for symbol in symbols]] @ features
        return normalize(np.exp(logits - logits.max()))
    if think:
        # Keep the model's own short analysis in its context for the following option readout.
        media = payload["prompt"]
        prefix = media["prompt_string"].removesuffix("<think>\n\n</think>\n\n") + "<think>\n"
        thought = client.post("/completion", json={
            "prompt": {**media, "prompt_string": prefix}, "n_predict": 96,
            "stop": ["</think>"], "temperature": 0, "cache_prompt": True,
        })
        thought.raise_for_status()
        media["prompt_string"] = prefix + thought.json()["content"] + "\n</think>\n\n"
        payload["cache_prompt"] = True
    response = client.post("/completion", json=payload)
    response.raise_for_status()
    body = response.json()
    rows = body.get("completion_probabilities") or body.get("probs") or []
    if not rows:
        raise ValueError("Visual decoder returned no option probabilities")
    by_text = {r["token"]: float(r["prob"]) for r in rows[0].get("top_probs", []) if r["token"] in symbols}
    if set(by_text) != set(symbols) or sum(by_text.values()) < 0.999:
        raise ValueError(f"Visual decoder did not score every allowed label: {sorted(by_text)}")
    return normalize([by_text[s] for s in symbols])


def detail_image(image, side=1024, compress_level=6):
    """Raise the input area to the target while retaining the aspect ratio."""
    with Image.open(BytesIO(image)) as original:
        scale = math.sqrt(side**2 / (original.width * original.height))
        if scale <= 1:
            return image
        size = round(original.width * scale), round(original.height * scale)
        resized = original.convert("RGB").resize(size, Image.Resampling.LANCZOS)
        buffered = BytesIO()
        resized.save(buffered, format="PNG", compress_level=compress_level)
        return buffered.getvalue()


def sentiment_language(question):
    words = str(question["instructions"]).lower()
    criteria = question.get("criteria")
    if "image" not in words:
        return None
    if (question["type"] == "choice" and "arabic" in words and "sentiment" in words
            and isinstance(criteria, dict) and set(criteria) == {"negative", "neutral", "positive"}):
        return "ar"
    if question["type"] == "noul" and "review" in words and re.search(r"\bpositive (opinion|sentiment)\b", words):
        return "en"
    return None


def sentiment_text(image_path, data, language):
    lang = LANGUAGES[language]
    run = subprocess.run([str(TESSERACT), str(image_path), "stdout", "-l", lang,
                          "--tessdata-dir", str(data), "--oem", "1", "--psm", "6"],
                         stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True, timeout=20,
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return clean_ocr_text(run.stdout, language)


def clean_ocr_text(raw, language):
    words = raw.decode("utf-8", errors="replace").split()
    if language == "ar":
        words = ["@user" if w.startswith("@") else "http" if w.startswith("http") else w for w in words]
    return " ".join(words)


class TextSentiment:
    def __init__(self, checkpoint, native=False, cuda=False):
        self.checkpoint = checkpoint
        self.models = {}
        self.cuda = cuda
        self.reader = None
        if native:
            try:
                self.reader = TesseractReader(TESSERACT, checkpoint / "tessdata")
            except (OSError, AttributeError):
                pass

    @torch.inference_mode()
    def probs(self, image_path, question, language):
        if self.reader is None:
            text = sentiment_text(image_path, self.checkpoint / "tessdata", language)
        else:
            text = clean_ocr_text(self.reader.read(image_path, language), language)
        if not text:
            return None
        if language not in self.models:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            path = self.checkpoint / f"sentiment-{language}"
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            use_gpu = self.cuda and torch.cuda.is_available() and torch.cuda.mem_get_info()[0] > 2560 * 2**20
            device = "cuda" if use_gpu else "cpu"
            model = load_model(AutoModelForSequenceClassification, path, dtype=torch.float16 if use_gpu else None)
            model = model.to(device).eval()
            print(f"Sentiment {language} ready on {device}", flush=True)
            self.models[language] = tokenizer, model
        tokenizer, model = self.models[language]
        inputs = tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(model.device)
        values = model(**inputs).logits[0].float().softmax(-1).cpu().numpy()
        by_label = {label.lower(): values[i] for i, label in model.config.id2label.items()}
        keys = ("negative", "positive") if language == "en" else options(question)[0]
        return normalize([by_label[k] for k in keys])


class ExpandedLaya:
    def __init__(self, checkpoint, client):
        self.checkpoint = checkpoint
        self.client = client
        self.base = None
        head = checkpoint / "vision-qwen" / QWEN_HEAD
        self.qwen_readout = None
        if head.is_file():
            with safe_open(head, framework="pt") as readout:
                if (readout.metadata() or {}).get("symbols") != SYMBOLS:
                    raise ValueError("Qwen decision head labels differ from the decoder labels")
                rows = readout.get_tensor("output.weight").numpy()
            if rows.ndim != 2 or rows.shape[0] != len(SYMBOLS) or not np.isfinite(rows).all():
                raise ValueError("Invalid Qwen decision head")
            self.qwen_readout = rows
        self.clip = self.processor = None
        self.weights = None
        self.sentiment = None
        self.ocr_languages = set()
        self.count_readout = 0
        self.count_detail = False
        self.count_side = 1024
        self.count_compress = 6
        self.skip_certain_base = False
        self.base_skips = 0
        stored = checkpoint / "fusion.safetensors"
        if stored.exists():
            self.load_fusion(stored)
        else:
            self.base = self.load_base()

    def load_base(self):
        import laya

        base_path = self.checkpoint / "laya"
        if not base_path.is_dir():
            raise FileNotFoundError(base_path)
        return laya.load_vlm(str(base_path), device="cuda", dtype="bf16")

    def load_fusion(self, path):
        state = load_file(path)
        weights = state[FUSION].numpy()
        if (weights.shape not in {(2, 2), (4, 2)} or not np.isfinite(weights).all()
                or (weights[:, 0] < 0).any() or (weights[:, 1] <= 0).any()):
            raise ValueError("Expected nonnegative Laya and positive visual fusion weights")
        if not np.allclose(weights.sum(axis=1), 1):
            raise ValueError("Fusion weights must sum to one in each row")
        if weights[:, 0].any():
            if self.base is None:
                self.base = self.load_base()
        else:
            self.base = None
        self.weights = weights
        native_ocr = OCR_NATIVE in state and bool(state[OCR_NATIVE].item())
        sentiment_cuda = SENTIMENT_CUDA in state and bool(state[SENTIMENT_CUDA].item())
        self.sentiment = TextSentiment(self.checkpoint, native=native_ocr, cuda=sentiment_cuda) if len(weights) == 4 else None
        flags = state[OCR_ENABLED].tolist() if OCR_ENABLED in state else []
        if flags and (len(flags) != 2 or self.sentiment is None):
            raise ValueError("Invalid sentiment route flags")
        self.ocr_languages = {lang for lang, enabled in zip(("ar", "en"), flags) if enabled}
        self.count_readout = int(state[COUNT_READOUT].item()) if COUNT_READOUT in state else 0
        self.count_detail = bool(state[COUNT_DETAIL].item()) if COUNT_DETAIL in state else False
        self.count_side = int(state[COUNT_SIDE].item()) if COUNT_SIDE in state else 1024
        if not 1 <= self.count_side <= 1024:
            raise ValueError("Invalid count image size")
        self.count_compress = 1 if COUNT_SIDE in state else 6
        self.skip_certain_base = bool(state[SKIP_CERTAIN_BASE].item()) if SKIP_CERTAIN_BASE in state else False
        if self.count_readout not in {0, 1, 2}:
            raise ValueError("Invalid count readout mode")

    @torch.inference_mode()
    def clip_probs(self, im, labels):
        if self.clip is None:
            from transformers import AutoProcessor, CLIPModel

            checkpoint = self.checkpoint / "vision-clip"
            enough = torch.cuda.mem_get_info()[0] > 1500 * 2**20
            self.clip_device = torch.device("cuda" if enough else "cpu")
            self.clip_dtype = torch.float16 if enough else torch.float32
            self.clip = load_model(CLIPModel, checkpoint, dtype=self.clip_dtype)
            self.clip = self.clip.to(self.clip_device).eval()
            self.processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
            print(f"CLIP ready on {self.clip_device}", flush=True)
        captions = [f"a photo of a {label}." for label in labels]
        inputs = self.processor(text=captions, images=im, return_tensors="pt", padding=True, truncation=True)
        inputs = inputs.to(device=self.clip_device, dtype=self.clip_dtype)
        logits = self.clip(**inputs).logits_per_image[0].float()
        return normalize(logits.softmax(-1).cpu().numpy())

    @torch.inference_mode()
    def distributions(self, image_path, questions):
        image_data = image_path.read_bytes()
        branches = {}
        with Image.open(image_path) as im:
            im = im.convert("RGB")
            can_skip = self.base is None or (
                self.skip_certain_base and all(q["type"] != "score" for q in questions.values())
            )
            base = None if can_skip else self.base.predict({"image": im}, questions)["answers"]
            for qid, question in questions.items():
                _, descriptions = options(question)
                language = sentiment_language(question) if self.sentiment else None
                visual = self.sentiment.probs(image_path, question, language) if language in self.ocr_languages else None
                if is_label_matching(question, descriptions):
                    visual, route = self.clip_probs(im, descriptions), 1
                elif visual is not None:
                    route = 2 if language == "ar" else 3
                else:
                    mode = self.count_readout if question["type"] == "score" else 0
                    source = image_data
                    if self.count_detail and question["type"] == "score":
                        source = detail_image(image_data, self.count_side, self.count_compress)
                    visual = qwen_probs(self.client, source, question, descriptions,
                                        direct=mode > 0, think=mode == 2, readout=self.qwen_readout)
                    route = 0
                branches[qid] = visual, route
            if base is None:
                if self.base is None or all(visual_winner_is_fixed(p, self.weights[r]) for p, r in branches.values()):
                    self.base_skips += 1
                    return {qid: (np.full_like(p, 1 / p.size), p, r) for qid, (p, r) in branches.items()}
                base = self.base.predict({"image": im}, questions)["answers"]
        return {qid: (as_probs(questions[qid], base[qid]), p, r) for qid, (p, r) in branches.items()}

    def predict(self, image_path, questions, ablation=False):
        if self.weights is None:
            raise RuntimeError("Checkpoint is missing fusion weights")
        answers = {}
        for qid, (base, visual, route) in self.distributions(Path(image_path), questions).items():
            p = visual if ablation else fuse(base, visual, self.weights[route])
            answers[qid] = answer_from_probs(questions[qid], p)
        return {"answers": answers}
