# SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
# SPDX-License-Identifier: Apache-2.0

mode=$1
run=/checkpoints/$2
export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1
export SNOWMOON_CHAR_BEST_CHECKPOINT="$run/best.chk"

if [ "$mode" = rehearse ]; then
    mkdir "$run"
    cp /tmp/char-source.tar.gz "$run/source.tar.gz"
elif [ "$mode" = convergence ]; then
    mkdir -p "$run"
    if [ ! -f "$run/source.tar.gz" ]; then
        cp /tmp/char-source.tar.gz "$run/source.tar.gz.partial"
        mv "$run/source.tar.gz.partial" "$run/source.tar.gz"
    fi
elif [ -f "$run/completed.txt" ]; then
    cat "$run/completed.txt"
    exit 0
fi

cd "$(mktemp -d)"
sha256sum "$run/source.tar.gz"
tar -xzf "$run/source.tar.gz"
runner="/opt/snowmoon/build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"

train() {
    local steps=$1
    local output=$2
    shift 2
    local resume=()
    if [ "$#" -gt 0 ]; then resume=(--resume "$1" --overwrite); fi
    "$runner" examples/tiny_gpt/shakespeare_char.lua --data build/tiny-shakespeare.txt \
        --steps "$steps" --device cuda --microbatch 8 --validation-batches 200 \
        --checkpoint "$output" "${resume[@]}"
}

checkpoint_step() {
    SNOWMOON_INSPECT_CHECKPOINT="$1" "$runner" -e '
        local files = require("snowmoon.core.checkpoint_file")
        local codec = require("snowmoon.checkpoint.codec")
        local state = files.with_file(os.getenv("SNOWMOON_INSPECT_CHECKPOINT"), "rb", function(file)
            return codec.read(file, { training = true }).training
        end)
        assert(type(state) == "table" and type(state.step) == "number", "missing checkpoint step")
        print(state.step)
    '
}
validation() { awk -v step="$1" '$1 == "Validation" && $2 == step && $4 == "loss" { line = $0 }
    END { if (!line) exit 1; print line }' "$2"; }

convergence_trial() {
    local precision=$1 trial="$run/$1"
    local resume=()
    mkdir -p "$trial"
    if [ -s "$trial/completed.txt" ]; then
        cat "$trial/completed.txt"
        return
    fi
    if [ -f "$trial/latest.chk" ]; then resume=("$trial/latest.chk"); fi
    printf '\nConvergence trial | %s matmul | target update 1750\n' "$precision"
    SNOWMOON_CHAR_MATMUL="$precision" SNOWMOON_CHAR_BEST_CHECKPOINT="$trial/best.chk" \
        train 1750 "$trial/latest.chk" "${resume[@]}" 2>&1 | tee -a "$trial/training.log"
    test "$(checkpoint_step "$trial/latest.chk")" = 1750
    test -s "$trial/best.chk"
    validation 1750 "$trial/training.log" | tee "$trial/completed.txt"
    sync /checkpoints
}

if [ "$mode" = convergence ]; then
    convergence_trial float32
    convergence_trial bfloat16
    "$runner" benchmarks/shakespeare_char/compare_convergence.lua "$run/float32/training.log" "$run/bfloat16/training.log"
elif [ "$mode" = rehearse ]; then
    train 250 "$run/rehearsal.chk" 2>&1 | tee "$run/rehearsal.log"
    test "$(checkpoint_step "$run/rehearsal.chk")" = 250
    validation 250 "$run/rehearsal.log" > "$run/rehearsal-validation.txt"
    sync /checkpoints
    printf 'Persisted update 250 on Modal Volume\n'
else
    if [ ! -s "$run/rehearsal-validation.txt" ]; then
        test "$(checkpoint_step "$run/rehearsal.chk")" = 250
        validation 250 "$run/rehearsal.log" > "$run/rehearsal-validation.txt.partial"
        mv "$run/rehearsal-validation.txt.partial" "$run/rehearsal-validation.txt"
    fi
    checkpoint="$run/rehearsal.chk"
    if [ -f "$run/latest.chk" ]; then
        checkpoint="$run/latest.chk"
    else
        test "$(checkpoint_step "$checkpoint")" = 250
        SNOWMOON_CHAR_RESUME_LOSS=$(awk '{ print $5 }' "$run/rehearsal-validation.txt")
        export SNOWMOON_CHAR_RESUME_LOSS
    fi
    train 5000 "$run/latest.chk" "$checkpoint" 2>&1 | tee -a "$run/training.log"
    test "$(checkpoint_step "$run/latest.chk")" = 5000
    validation 5000 "$run/training.log" | tee "$run/completed.txt"
    sync /checkpoints
fi
