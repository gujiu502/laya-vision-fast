"""Export the Qwen trunk and the output rows used by ExpandedLaya."""

import argparse
from pathlib import Path

import gguf
from safetensors.torch import save_file
import torch

from expanded_laya import QWEN_HEAD, SYMBOLS


def prune(source, output):
    target = output / "model.gguf"
    head = output / QWEN_HEAD
    if target.exists() or head.exists():
        raise FileExistsError(output)
    reader = gguf.GGUFReader(source)
    vocab = reader.get_field("tokenizer.ggml.tokens").contents()
    ids = [vocab.index(symbol) for symbol in SYMBOLS]
    if len(set(ids)) != len(SYMBOLS) or any(vocab.count(symbol) != 1 for symbol in SYMBOLS):
        raise ValueError("Expected one Qwen vocabulary row per answer symbol")
    output_tensor = next(t for t in reader.tensors if t.name == "output.weight")
    rows = gguf.dequantize(output_tensor.data[ids], output_tensor.tensor_type)
    assert rows.shape == (len(SYMBOLS), output_tensor.shape[0])
    trunk = [tensor for tensor in reader.tensors if tensor.name != output_tensor.name]
    architecture = reader.get_field("general.architecture").contents()
    if architecture != "qwen35":
        raise ValueError(f"Unexpected model architecture: {architecture}")
    writer = gguf.GGUFWriter(target, architecture, endianess=reader.endianess)
    excluded = {"general.architecture", "general.alignment"}
    for name, field in reader.fields.items():
        if not name.startswith("GGUF.") and name not in excluded:
            value_kind = field.types[0]
            item_kind = field.types[-1] if value_kind == gguf.GGUFValueType.ARRAY else None
            if (value := field.contents()) is not None:
                writer.add_key_value(name, value, value_kind, sub_type=item_kind)
    if (alignment := reader.get_field("general.alignment")) is not None:
        writer.add_custom_alignment(alignment.contents())
    for tensor in trunk:
        data = tensor.data
        writer.add_tensor_info(tensor.name, data.shape, data.dtype, data.nbytes, tensor.tensor_type)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_ti_data_to_file()
    for tensor in trunk:
        writer.write_tensor_data(tensor.data, tensor_endianess=reader.endianess)
    writer.close()
    save_file({"output.weight": torch.from_numpy(rows)}, head, metadata={"symbols": SYMBOLS})
    assert source.stat().st_size - target.stat().st_size >= output_tensor.n_bytes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    prune(args.source, args.output)
