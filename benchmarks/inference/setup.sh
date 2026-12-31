# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

# Setup helpers for run.sh. Preflight and installation are outside the timed requests.
benchmark_gpu_uuid='^GPU-[[:xdigit:]]{8}(-[[:xdigit:]]{4}){3}-[[:xdigit:]]{12}$'

write_source_snapshot() {
    git log -1 --format='Engine HEAD %H' || return
    git status --short || return
    printf 'LuaJIT revision %s\n' "$(cat third-party/luajit.commit)"
}

check_tools() {
    for tool in nvidia-smi python3 timeout make cc sha256sum; do
        command -v "$tool" >/dev/null || { echo "Missing Linux dependency: $tool" >&2; exit 1; }
    done
}

select_gpu() {
    if [[ -n $gpu_uuid ]]; then export CUDA_VISIBLE_DEVICES="$gpu_uuid"; fi
    if [[ $gpu_sample_ms == 0 ]]; then return; fi
    command -v stdbuf >/dev/null || { echo "GPU sampling requires stdbuf" >&2; return 1; }
    local uuid=${CUDA_VISIBLE_DEVICES-0}
    if [[ $uuid == 0 ]]; then
        uuid=$(nvidia-smi --query-gpu=uuid --format=csv,noheader) || return
    fi
    if [[ ! $uuid =~ $benchmark_gpu_uuid ]]; then
        echo "GPU sampling requires one physical GPU. Select it with --gpu GPU-UUID." >&2
        return 1
    fi
    export CUDA_VISIBLE_DEVICES="$uuid" SNOWMOON_SAMPLE_GPU_UUID="$uuid"
}

check_gpu() {
    local selected=()
    if [[ ${CUDA_VISIBLE_DEVICES:-} =~ $benchmark_gpu_uuid ]]; then selected=(-i "$CUDA_VISIBLE_DEVICES"); fi
    nvidia-smi "${selected[@]}" --query-gpu=uuid,name,compute_cap,memory.total,memory.used,driver_version,pci.bus_id \
        --format=csv | tee "$output/environment.txt"
    # Query CUDA from the process so this check honors CUDA_VISIBLE_DEVICES.
    python3 - "$PYTORCH_VERSION" "$PYTORCH_CUDA" "$GPU_NAME" "$GPU_CAPABILITY" \
        "$GPU_MIN_TOTAL_MIB" "$GPU_MIN_FREE_MIB" "$output" <<'PY' | tee -a "$output/environment.txt"
import csv
import json
import os
from pathlib import Path
import sys
import torch
assert torch.cuda.device_count() == 1, "Expose exactly one GPU"
torch_version, cuda_version, name, capability, min_total, min_free, output = sys.argv[1:]
assert torch.__version__.split("+")[0] == torch_version and torch.version.cuda == cuda_version, "Use the pinned PyTorch image"
p = torch.cuda.get_device_properties(0)
assert p.major >= 8 and torch.cuda.is_bf16_supported(), "Native CUDA BF16 unavailable"
assert not name or name in p.name, f"Expected GPU matching {name}, got {p.name}"
assert not capability or capability == f"{p.major}.{p.minor}", f"Expected compute capability {capability}, got {p}"
free, _ = torch.cuda.mem_get_info()
assert p.total_memory >= int(min_total) * 1024**2, f"Hardware profile requires {min_total} MiB total VRAM"
assert free >= int(min_free) * 1024**2, f"Hardware profile requires {min_free} MiB free VRAM"
with (Path(output) / "environment.txt").open() as stream:
    devices = list(csv.reader(stream, skipinitialspace=True))[1:]
drivers = {row[5] for row in devices}
environment = dict(
    schema="snowmoon.benchmark.cuda_environment.v1",
    gpu_uuid=devices[0][0] if len(devices) == 1 else None,
    gpu_name=p.name, capability=f"{p.major}.{p.minor}", memory_bytes=p.total_memory,
    driver=next(iter(drivers)) if len(drivers) == 1 else None,
    torch=str(torch.__version__), cuda=torch.version.cuda,
    cpu_threads=len(os.sched_getaffinity(0)),
)
with (Path(output) / "environment.json").open("w") as stream:
    json.dump(environment, stream, sort_keys=True)
    stream.write("\n")
print(torch.__version__, torch.version.cuda, p, flush=True)
print(f"Free VRAM before benchmark: {free // 1024**2} MiB", flush=True)
PY
}

prepare_luajit() {
    if [[ -n ${SNOWMOON_BENCH_LUAJIT:-} ]]; then
        runner=$SNOWMOON_BENCH_LUAJIT
        [[ -x $runner ]] || { echo "Snowmoon LuaJIT is unavailable: $runner" >&2; return 1; }
        return
    fi
    local build=()
    if command -v timeout >/dev/null 2>&1; then build=(timeout 180s); fi
    runner="$PWD/build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
    if [[ -f luajit-source/src/luajit.c ]]; then
        runner="$PWD/luajit-source/src/luajit"
        if [[ ! -x $runner ]]; then
            if [[ $(uname -s) == Darwin ]]; then export MACOSX_DEPLOYMENT_TARGET=${MACOSX_DEPLOYMENT_TARGET:-11.0}; fi
            "${build[@]}" make -C luajit-source -j4 BUILDMODE=static >&2
        fi
    else
        if [[ $offline == 1 && ! -x $runner ]]; then
            echo "Offline mode requires bundled LuaJIT source or an existing pinned build" >&2
            return 1
        fi
        [[ -x $runner ]] || "${build[@]}" make -j4 luajit >&2
    fi
}

prepare_checkpoint() {
    mkdir -p "$checkpoint"
    checkpoint=$(cd "$checkpoint" && pwd)
    local base="https://huggingface.co/$repository/resolve/$revision"
    printf 'Checkpoint %s at %s\n' "$repository" "$revision" | tee -a "$output/environment.txt"
    fetch() {
        local file=$1
        [[ -s $checkpoint/$file ]] && return
        [[ $offline == 0 ]] || { echo "Missing cached checkpoint file: $checkpoint/$file" >&2; return 1; }
        curl -fsSL --retry 2 --retry-max-time 240 --max-time 180 "$base/$file" -o "$checkpoint/$file.part"
        mv "$checkpoint/$file.part" "$checkpoint/$file"
    }
    fetch config.json
    fetch model.safetensors.index.json
    local file
    while read -r _ file; do fetch "$file"; done < "$manifest"
    (cd "$checkpoint" && sha256sum -c) < "$manifest" | tee "$output/checkpoint.sha256.log"
}

prepare_references() {
    if [[ $offline == 1 ]]; then
        python3 - "$references/requirements.txt" <<'PY'
from importlib.metadata import version
import sys

with open(sys.argv[1]) as requirements:
    for requirement in requirements:
        name, expected = requirement.strip().split("==")
        assert version(name) == expected, f"Offline mode requires {name}=={expected}"
PY
    else
        timeout 180s python3 -m pip install --disable-pip-version-check -q -r "$references/requirements.txt"
    fi
}
