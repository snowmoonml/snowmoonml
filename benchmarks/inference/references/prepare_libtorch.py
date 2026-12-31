# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

"""Build the C++ Mistral reference from the installed PyTorch SDK."""

import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess


def weights_manifest(checkpoint, output):
    config = json.loads((checkpoint / "config.json").read_text())
    supported = {
        "model_type": "mistral",
        "hidden_act": "silu",
        "hidden_size": 4096,
        "intermediate_size": 14336,
        "max_position_embeddings": 32768,
        "num_attention_heads": 32,
        "num_hidden_layers": 32,
        "num_key_value_heads": 8,
        "rms_norm_eps": 1e-5,
        "rope_theta": 1000000.0,
        "sliding_window": None,
        "tie_word_embeddings": False,
        "vocab_size": 32768,
    }
    if any(config[key] != value for key, value in supported.items()):
        raise ValueError("the C++ reference expects the pinned Mistral-7B-v0.3 architecture")
    if config.get("rope_scaling") is not None or config.get("attention_bias", False):
        raise ValueError("the C++ reference requires unscaled RoPE and bias-free attention")

    weight_map = json.loads((checkpoint / "model.safetensors.index.json").read_text())["weight_map"]
    rows = []
    seen = set()
    for name in sorted(set(weight_map.values())):
        if Path(name).name != name or any(ch.isspace() for ch in name):
            raise ValueError(f"invalid shard name {name}")
        shard = checkpoint / name
        with shard.open("rb") as stream:
            length, = struct.unpack("<Q", stream.read(8))
            if not 0 < length < 2**20:
                raise ValueError(f"invalid header length in {name}")
            header = json.loads(stream.read(length))
        payload_offset = 8 + length
        for weight, descriptor in header.items():
            if weight == "__metadata__":
                continue
            start, end = descriptor["data_offsets"]
            shape = descriptor["shape"]
            if (weight in seen or weight_map.get(weight) != name or any(ch.isspace() for ch in weight)
                    or descriptor["dtype"] != "BF16" or any(d <= 0 for d in shape)
                    or not 0 <= start <= end <= shard.stat().st_size - payload_offset
                    or end - start != math.prod(shape) * 2):
                raise ValueError(f"invalid tensor {weight} in {name}")
            rows.append(" ".join(map(str, (weight, name, payload_offset + start, end - start, len(shape), *shape))))
            seen.add(weight)
    if seen != set(weight_map):
        raise ValueError("checkpoint index and shard headers differ")
    output.write_text("\n".join(rows) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    weights_manifest(args.checkpoint, args.output / "mistral.weights")

    import torch

    sdk = Path(torch.__file__).resolve().parent
    cuda = Path(os.environ.get("CUDA_HOME", "/usr/local/cuda"))
    library = sdk / "lib"
    source = Path(__file__).with_name("libtorch_reference.cpp")
    subprocess.run([
        os.environ.get("CXX", "c++"), "-std=c++17", "-O2",
        f"-D_GLIBCXX_USE_CXX11_ABI={int(torch._C._GLIBCXX_USE_CXX11_ABI)}",
        f"-I{sdk / 'include'}", f"-I{cuda / 'include'}", str(source),
        f"-L{library}", f"-Wl,-rpath,{library}",
        "-ltorch", "-ltorch_cpu", "-ltorch_cuda", "-lc10_cuda", "-lc10",
        "-o", str(args.output / "libtorch-reference"),
    ], check=True)
    print(f"Built against PyTorch {torch.__version__}, CUDA {torch.version.cuda}", flush=True)


if __name__ == "__main__":
    main()
