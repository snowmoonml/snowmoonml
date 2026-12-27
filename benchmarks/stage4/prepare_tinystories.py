#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0
"""Prepare the pinned TinyStories-1M benchmark artifact and reference fixture.

This is a development-time helper only (Snowmoon itself has no Python runtime).
It downloads the pinned HuggingFace checkpoint, converts its tied PyTorch state
dict into a standalone Safetensors file, and writes selected independent
PyTorch/Transformers reference values for `benchmarks/stage4/pretrained.lua`.
Requires: torch, transformers, safetensors (verified with torch 2.16.0,
transformers 5.27.1, safetensors 0.8.0).
"""
import argparse
import hashlib
import json
import os
import subprocess
from pathlib import Path

REPO = "roneneldan/TinyStories-1M"
REVISION = "77f1b168e219585646439073245fe87e56b3023e"
FILES = ["config.json", "vocab.json", "merges.txt", "tokenizer_config.json",
         "special_tokens_map.json", "pytorch_model.bin"]
PROMPTS = [("Once upon a time, there was a little girl named Lily.", 8), ("The little dog", 6)]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--long-reference", type=Path, default=None)
    parser.add_argument("--finetune-reference", type=Path, default=None)
    args = parser.parse_args()
    long_reference = args.long_reference or args.reference.with_name("tinystories_long_reference.json")
    finetune_reference = args.finetune_reference or args.reference.with_name("tinystories_finetune_reference.json")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = output / name
        if target.exists():
            continue
        url = f"https://huggingface.co/{REPO}/resolve/{REVISION}/{name}"
        subprocess.run(["curl", "-sL", "--fail", "--max-time", "180", "-o", str(target), url], check=True)

    import torch
    from transformers import AutoTokenizer, GPTNeoForCausalLM
    from safetensors.torch import save_file

    model = GPTNeoForCausalLM.from_pretrained(str(output), torch_dtype=torch.float32).eval()
    tokenizer = AutoTokenizer.from_pretrained(str(output))
    state = {key: value.detach().cpu().contiguous().clone() for key, value in model.state_dict().items()}
    save_file(state, str(output / "engine.safetensors"))
    config = json.load(open(output / "config.json"))

    def sampled(row):
        top = torch.topk(row, 5)
        return {
            "top5_indices": top.indices.tolist(),
            "top5_values": [round(float(value), 7) for value in top.values.tolist()],
            "first8": [round(float(row[index]), 7) for index in range(8)],
        }

    prompts = []
    for text, steps in PROMPTS:
        ids = tokenizer.encode(text)
        with torch.no_grad():
            logits = model(torch.tensor([ids])).logits[0]
        entry = {
            "text": text,
            "hf_ids": ids,
            "engine_ids": [value + 1 for value in ids],
            "positions": [sampled(logits[position]) for position in range(len(ids))],
            "greedy_steps": [],
        }
        current = list(ids)
        with torch.no_grad():
            for _ in range(steps):
                step_logits = model(torch.tensor([current])).logits[0, -1]
                token = int(torch.argmax(step_logits).item())
                entry["greedy_steps"].append({"hf_token": token, "engine_token": token + 1,
                                              "logits": sampled(step_logits)})
                current.append(token)
        prompts.append(entry)

    reference = {
        "model": REPO,
        "revision": REVISION,
        "files_sha256": {name: sha256(output / name) for name in FILES + ["engine.safetensors"]},
        "versions": {"torch": torch.__version__, "transformers": __import__("transformers").__version__,
                     "safetensors": __import__("safetensors").__version__},
        "config": config,
        "prompts": prompts,
    }
    args.reference.write_text(json.dumps(reference, indent=2) + "\n")

    long_text = ""
    sentence = "Once upon a time, there was a little girl named Lily. "
    long_ids = []
    while len(long_ids) < 260:
        long_text += sentence
        long_ids = tokenizer.encode(long_text)[:260]
    long_hf_ids = tokenizer.encode(long_text)[:260]
    with torch.no_grad():
        long_logits = model(torch.tensor([long_hf_ids])).logits[0]
    long_positions = [0, 127, 250, 254, 255, 256, 257, 258, 259]
    long_fixture = {
        "model": REPO,
        "revision": REVISION,
        "sequence_length": 260,
        "window_size": config["window_size"],
        "prefill_split": 200,
        "hf_ids": long_hf_ids,
        "engine_ids": [value + 1 for value in long_hf_ids],
        "positions": [{"position": position, **sampled(long_logits[position])} for position in long_positions],
    }
    long_reference.write_text(json.dumps(long_fixture, indent=2) + "\n")

    import torch.nn.functional as F
    finetune_text = PROMPTS[0][0]
    finetune_engine_ids = tokenizer.encode(finetune_text)
    finetune_hf_ids = [value - 1 for value in finetune_engine_ids]
    model.zero_grad(set_to_none=True)
    model.train()
    finetune_logits = model(torch.tensor([finetune_hf_ids])).logits[0]
    finetune_targets = torch.tensor(finetune_hf_ids[1:])
    finetune_loss = F.cross_entropy(finetune_logits[:-1], finetune_targets)
    finetune_loss.backward()

    def grad_samples(name, rows, columns):
        parameter = dict(model.named_parameters()).get(name)
        assert parameter is not None, "missing parameter " + name
        gradient = parameter.grad
        assert gradient is not None, "missing gradient " + name
        return {
            "name": name,
            "rows": rows,
            "columns": columns,
            "values": [[round(float(gradient[row, column]), 9) for column in columns] for row in rows],
        }

    finetune_fixture = {
        "model": REPO,
        "revision": REVISION,
        "parameter_count": sum(1 for _ in model.parameters()),
        "text": finetune_text,
        "engine_ids": finetune_engine_ids,
        "loss": round(float(finetune_loss.detach()), 9),
        "gradients": [
            grad_samples("transformer.wte.weight", [0, 1, finetune_hf_ids[0], finetune_hf_ids[1], finetune_hf_ids[-1]],
                [0, 1, 2, 3]),
            grad_samples("transformer.h.0.attn.attention.q_proj.weight", [0, 1, 3], [0, 1, 2]),
            grad_samples("transformer.h.7.mlp.c_proj.weight", [0, 2, 5], [0, 1, 4]),
            {
                "name": "transformer.ln_f.bias",
                "rows": [0, 1, 2, 3, 4],
                "columns": [0],
                "values": [[round(float(dict(model.named_parameters())["transformer.ln_f.bias"].grad[index]), 9)]
                           for index in [0, 1, 2, 3, 4]],
            },
        ],
    }
    finetune_reference.write_text(json.dumps(finetune_fixture, indent=2) + "\n")
    print("wrote", args.reference, "engine.safetensors", (output / "engine.safetensors").stat().st_size)


if __name__ == "__main__":
    main()
