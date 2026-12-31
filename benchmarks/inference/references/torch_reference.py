# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

"""PyTorch reference for long_context.lua."""

import argparse
import json
import os
from pathlib import Path
from time import perf_counter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("context", type=int, choices=(2048, 4096, 8192, 16384, 24576, 32768))
    parser.add_argument("--trials", type=int, default=3)
    parser.add_argument("--generated", type=int, default=512)
    parser.add_argument("--probe", type=Path)
    parser.add_argument("--profile-only", action="store_true")
    args = parser.parse_args()
    sustained_ms = int(os.environ.get("SMOLLM_SUSTAINED_MS", "0"))
    if args.trials < 1 or args.generated < 2 or sustained_ms < 0:
        parser.error("require positive trials, at least two generated tokens, and a nonnegative duration")

    import torch
    import transformers

    torch.backends.cuda.matmul.allow_tf32 = False
    load_start = perf_counter()
    model = transformers.AutoModelForCausalLM.from_pretrained(
        args.checkpoint,
        dtype=torch.bfloat16,
        attn_implementation="sdpa",
        device_map={"": "cuda:0"},
        local_files_only=True,
    ).eval()
    def pool():
        return {
            "allocated_bytes": torch.cuda.memory_allocated(),
            "reserved_bytes": torch.cuda.memory_reserved(),
            "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
        }

    if sustained_ms:
        torch.cuda.synchronize()
        print(json.dumps({"runtime": "PyTorch", "stage": "load",
                          "elapsed_ms": (perf_counter() - load_start) * 1000, "pool": pool()}), flush=True)
    print(json.dumps({"torch": torch.__version__, "transformers": transformers.__version__,
                      "cuda": torch.version.cuda, "dtype": str(model.dtype)}), flush=True)

    def request(ids, count, tokens=None):
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        initial = pool() if sustained_ms else None
        start = perf_counter()
        result = model(ids, use_cache=True, logits_to_keep=1)
        token = result.logits.argmax(-1)
        first = token.item()
        first_at = perf_counter()
        prefill = pool() if sustained_ms else None
        if prefill:
            torch.cuda.reset_peak_memory_stats()
        if tokens is not None:
            tokens.append(first)
        for _ in range(1, count):
            result = model(token, past_key_values=result.past_key_values,
                           use_cache=True, logits_to_keep=1)
            token = result.logits.argmax(-1)
            if tokens is not None:
                tokens.append(token.item())
        last = token.item()
        finished = perf_counter()
        memory = pool()
        row = {
            "runtime": "PyTorch", "precision": "bfloat16", "context": ids.numel(),
            "generated": count, "first_token": first, "last_token": last,
            "ttft_ms": (first_at - start) * 1000, "decode_ms": (finished - first_at) * 1000,
            "total_ms": (finished - start) * 1000,
            "peak_allocated_bytes": memory["peak_allocated_bytes"],
            "peak_reserved_bytes": memory["peak_reserved_bytes"],
        }
        if prefill:
            row.update(start_pool=initial, prefill_pool=prefill, decode_pool=memory)
            for key in ("peak_allocated_bytes", "peak_reserved_bytes"):
                row[key] = max(row[key], prefill[key])
        return row

    with torch.inference_mode():
        ids = torch.tensor([[(i * 503) % model.config.vocab_size
                             for i in range(1, args.context + 1)]], device="cuda")
        warmup = ids[:, :512]
        if args.probe:
            logits = model(warmup, use_cache=True, logits_to_keep=1).logits
            args.probe.write_text(json.dumps(logits.float().flatten().tolist()) + "\n")
            del logits
        request(warmup, 16)
        if args.profile_only:
            from torch.profiler import ProfilerActivity, profile

            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as trace:
                row = request(ids, 2)
            events = sorted(trace.key_averages(), key=lambda event: event.self_device_time_total, reverse=True)
            row["operations"] = [
                {"name": event.key, "calls": event.count, "self_device_ms": event.self_device_time_total / 1000}
                for event in events[:30]
            ]
            row["sdpa_operators"] = sorted({event.key for event in events if "scaled_dot_product" in event.key})
            print(json.dumps(row), flush=True)
            return
        trial, measured_ms = 0, 0
        while trial < args.trials or measured_ms < sustained_ms:
            trial += 1
            row = request(ids, args.generated)
            measured_ms += row["total_ms"]
            print(json.dumps(dict(row, trial=trial)), flush=True)
        trace_path = os.environ.get("SMOLLM_TOKEN_TRACE")
        if trace_path:
            tokens = []
            request(ids, args.generated, tokens)
            Path(trace_path).write_text(json.dumps(tokens) + "\n")


if __name__ == "__main__":
    main()
