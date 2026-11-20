"""Install and verify the released model from pinned inputs."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
from zipfile import ZipFile

from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
import torch

from compact_weights import PACKED, pack_state


ROOT = Path(__file__).resolve().parent


def read_json(name):
    return json.loads((ROOT / name).read_text(encoding="utf-8"))


def digest(path, packed_payload=False):
    with path.open("rb") as file:
        if packed_payload:
            header_size = int.from_bytes(file.read(8), "little")
            file.seek(8 + header_size)
        return hashlib.file_digest(file, "sha256").hexdigest()


def verify(path, spec):
    if not path.is_file() or path.stat().st_size != spec["size"] or digest(path) != spec["sha256"]:
        raise ValueError(f"Checksum or length mismatch: {path}")
    return path


def download(url, path, spec):
    if not path.exists():
        pending = path.with_name(path.name + ".partial")
        if not pending.is_file() or pending.stat().st_size != spec["size"]:
            subprocess.run([
                "curl.exe", "--fail", "--location", "--continue-at", "-", "--retry", "3",
                "--connect-timeout", "30", "--output", str(pending), url,
            ], check=True)
        verify(pending, spec).replace(path)
    return verify(path, spec)


def english_slice(state):
    spec = read_json("sentiment-en-slice.json")
    for name in spec["source_only_keys"]:
        del state[name]
    for layer, removed in spec["removed"].items():
        prefix = f"roberta.encoder.layer.{layer}"
        blocked = set(removed)
        keep = torch.tensor([i for i in range(4096) if i not in blocked], dtype=torch.long)
        for part, axis in ((".intermediate.dense.weight", 0), (".intermediate.dense.bias", 0),
                           (".output.dense.weight", 1)):
            name = prefix + part
            state[name] = state[name].index_select(axis, keep)


@torch.inference_mode()
def build_expert(name, spec, stage, cache, upstream):
    target = stage / name
    target.mkdir()
    for filename, checksum in spec["files"].items():
        source = (upstream / name / filename) if upstream else Path(hf_hub_download(
            repo_id=spec["repo"], revision=spec["revision"], filename=filename, cache_dir=cache / "hub",
        ))
        verify(source, checksum)
        if filename != spec["source_weight"]:
            shutil.copyfile(source, target / filename)
            continue
        state = load_file(source) if source.suffix == ".safetensors" else torch.load(
            source, map_location="cpu", weights_only=True,
        )
        if name == "sentiment-en":
            english_slice(state)
        packed = target / PACKED
        pack_state(state, packed, spec["bits"])
        if digest(packed, packed_payload=True) != spec["packed_payload_sha256"]:
            raise ValueError(f"Rebuilt weights differ from the release: {name}")
    if name == "sentiment-en":
        shutil.copyfile(ROOT / "sentiment-en-config.json", target / "config.json")
    print(f"Verified {name}", flush=True)


def install_model(destination, cache, upstream):
    release = read_json("release-assets.json")
    sources = read_json("upstream-sources.json")["sources"]
    provenance = read_json("model-provenance.json")
    by_file = {item["file"]: item for item in provenance["components"]}
    if destination.is_dir():
        for name, item in by_file.items():
            if name.endswith(PACKED):
                spec = sources[name.split("/")[0]]
                if digest(destination / name, packed_payload=True) != spec["packed_payload_sha256"]:
                    raise ValueError(f"Existing model differs from release: {name}")
            else:
                verify(destination / name, item)
        print(f"Model already verified at {destination}", flush=True)
        return
    prefix = f"https://github.com/{release['repo']}/releases/download/{release['tag']}"
    core = release["core"]
    archive_path = download(f"{prefix}/{core['file']}", cache / core["file"], core)
    parts_tag = release.get("parts_tag", release["tag"])
    parts_prefix = f"https://github.com/{release['repo']}/releases/download/{parts_tag}"
    parts = [download(f"{parts_prefix}/{part['file']}", cache / part["file"], part)
             for part in release["parts"]]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent, prefix="laya-install-") as temp:
        stage = Path(temp) / "model"
        stage.mkdir()
        with ZipFile(archive_path) as archive:
            for name in release["core_files"]:
                verify(Path(archive.extract(name, stage)), by_file[name])
        name = "vision-qwen/model.gguf"
        with (stage / name).open("xb") as combined:
            for path in parts:
                with path.open("rb") as part:
                    shutil.copyfileobj(part, combined, length=8 * 2**20)
        verify(stage / name, by_file[name])
        for name, spec in sources.items():
            build_expert(name, spec, stage, cache, upstream)
        for item in provenance["components"]:
            path = stage / item["file"]
            item.update(sha256=digest(path), size=path.stat().st_size)
        (stage / "provenance.json").write_text(json.dumps(provenance, indent=2) + "\n", encoding="utf-8")
        stage.rename(destination)
    print(f"Verified model installed at {destination}", flush=True)


def install_runtime(cache):
    runtime = ROOT / ".runtime" / "llama-b12503"
    if (runtime / "llama-server.exe").is_file():
        return
    spec = read_json("upstream-sources.json")["runtime"]
    path = download(spec["url"], cache / spec["file"], spec)
    runtime.parent.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=runtime.parent, prefix="llama-install-") as temp:
        stage = Path(temp) / "runtime"
        with ZipFile(path) as archive:
            archive.extractall(stage)
        if not (stage / "llama-server.exe").is_file():
            raise ValueError("Official runtime package is missing llama-server.exe")
        stage.rename(runtime)
    print(f"Verified llama.cpp b12503 at {runtime}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=ROOT / "models" / "laya-vision-fast-r2")
    parser.add_argument("--cache", type=Path, default=ROOT / ".downloads")
    parser.add_argument("--upstream-dir", type=Path, help="Use verified inputs from an existing model download")
    args = parser.parse_args()
    cache = args.cache.resolve()
    cache.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    install_model(args.destination.resolve(), cache, args.upstream_dir)
    install_runtime(cache)


if __name__ == "__main__":
    main()
