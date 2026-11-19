"""Pack local PyTorch and safetensors checkpoints for one-time unpacking at load."""

import argparse
from pathlib import Path

from safetensors import safe_open
from safetensors.torch import load_file, save_file
import torch


PACKED = "model.compact.safetensors"
GROUP = 32
SCALE_SUFFIX = ".compact_scale"


def pack_tensor(tensor, bits):
    groups = tensor.float().unflatten(-1, (-1, GROUP))
    limit = (1 << (bits - 1)) - 1
    scales = (groups.abs().amax(dim=-1) / limit).clamp_min(2**-24).half()
    codes = (groups / scales.float().unsqueeze(-1)).round().clamp(-limit, limit).to(torch.int8)
    if bits == 4:
        codes = (codes + limit).to(torch.uint8)
        codes = codes[..., ::2] | (codes[..., 1::2] << 4)
    elif bits == 6:
        a, b, c, d = (codes + limit).to(torch.uint8).unflatten(-1, (-1, 4)).unbind(-1)
        codes = torch.stack((a | (b << 6), (b >> 2) | (c << 4), (c >> 4) | (d << 2)), dim=-1).flatten(-2)
    return codes, scales


def unpack(path, dtype):
    with safe_open(path, framework="pt") as reader:
        if (reader.metadata() or {}).get("format") != "group32-symmetric":
            raise ValueError(f"Unsupported compact weights: {path}")
        names = set(reader.keys())
        state = {}
        for name in sorted(names):
            if name.endswith(SCALE_SUFFIX):
                if name.removesuffix(SCALE_SUFFIX) not in names:
                    raise ValueError(f"Scale without a weight: {name}")
                continue
            weight = reader.get_tensor(name)
            if name + SCALE_SUFFIX in names:
                scale = reader.get_tensor(name + SCALE_SUFFIX)
                if scale.shape != weight.shape[:-1]:
                    raise ValueError(f"Invalid group scales for {name}")
                if weight.dtype == torch.uint8 and weight.shape[-1] == GROUP // 2:
                    codes = torch.stack((weight & 15, weight >> 4), dim=-1).flatten(-2)
                    weight = codes.to(dtype) - 7
                elif weight.dtype == torch.uint8 and weight.shape[-1] == GROUP * 3 // 4:
                    a, b, c = weight.unflatten(-1, (-1, 3)).unbind(-1)
                    codes = torch.stack((a & 63, (a >> 6) | ((b & 15) << 2),
                                         (b >> 4) | ((c & 3) << 4), c >> 2), dim=-1).flatten(-2)
                    weight = codes.to(dtype) - 31
                elif weight.dtype == torch.int8 and weight.shape[-1] == GROUP:
                    weight = weight.to(dtype)
                else:
                    raise ValueError(f"Invalid packed tensor: {name}")
                weight = (weight * scale.to(dtype).unsqueeze(-1)).flatten(-2)
            state[name] = weight.to(dtype) if weight.is_floating_point() else weight
    return state


def load_model(model_class, path, dtype=None):
    packed = path / PACKED
    if not packed.is_file():
        return model_class.from_pretrained(path, dtype=dtype, local_files_only=True)
    from transformers import AutoConfig

    config = AutoConfig.from_pretrained(path, local_files_only=True)
    if hasattr(model_class, "_model_mapping"):
        model_class = model_class._model_mapping[type(config)]
    dtype = dtype or torch.float32
    model, info = model_class.from_pretrained(
        None, config=config, state_dict=unpack(packed, dtype),
        dtype=dtype, local_files_only=True, output_loading_info=True,
    )
    if any(info.get(key) for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")):
        raise ValueError(f"Packed checkpoint does not match {path}: {info}")
    return model


@torch.inference_mode()
def pack(source, destination, bits):
    weights = load_file(source) if source.suffix == ".safetensors" else torch.load(
        source, map_location="cpu", weights_only=True,
    )
    pack_state(weights, destination, bits)


@torch.inference_mode()
def pack_state(weights, destination, bits):
    if destination.exists():
        raise FileExistsError(destination)
    state = {}
    for name, tensor in weights.items():
        if name.endswith(SCALE_SUFFIX):
            raise ValueError(f"Reserved tensor suffix: {name}")
        if (tensor.is_floating_point() and tensor.ndim >= 2 and tensor.numel() >= 4096
                and tensor.shape[-1] % GROUP == 0):
            state[name], state[name + SCALE_SUFFIX] = pack_tensor(tensor, bits)
        else:
            state[name] = tensor
    save_file(state, destination, metadata={"format": "group32-symmetric", "bits": str(bits)})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--bits", type=int, choices=(4, 6, 8), required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    pack(args.source, args.destination, args.bits)
