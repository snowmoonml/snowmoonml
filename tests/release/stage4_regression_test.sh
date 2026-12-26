#!/bin/sh
set -eu
LUAJIT=${1:?luajit path required}
scratch=$(mktemp -d)
trap 'rm -rf "$scratch"' EXIT
base="$scratch/base.log"
cand="$scratch/candidate.log"
cat > "$base" <<'EOF'
STAGE4 train_result passed_loss_decrease=true validation_initial=3.0 validation_final=2.0 train_initial_avg=2.9 train_final_avg=2.1
STAGE4 train_timing_median_ms forward=2.0 backward=4.0 optimizer=1.0 total_step=7.0 tokens_per_sec=1000
STAGE4 llama_result passed=true precision=float32 config=width:4,heads:2 checkpoint_parameter_error=0 checkpoint_logits_error=0 cached_max_error=0.000001 decode_max_error=0.000002 tolerance=0.00005
STAGE4 llama_timing_median_ms forward=2.0 backward=4.0 total_step=6.0
EOF
cp "$base" "$cand"
"$LUAJIT" benchmarks/stage4/regression.lua check "$base" "$cand" 0.1 > "$scratch/pass.log"
grep -q "PASS STAGE4 regression check" "$scratch/pass.log"
sed 's/total_step=6.0/total_step=7.0/' "$base" > "$cand"
if "$LUAJIT" benchmarks/stage4/regression.lua check "$base" "$cand" 0.1 > "$scratch/fail.log" 2>&1; then
    echo "expected timing regression failure" >&2; exit 1
fi
grep -q "timing regression" "$scratch/fail.log"
sed 's/total_step=6.0/total_step=6.0/; s/tokens_per_sec=1000/tokens_per_sec=800/' "$base" > "$cand"
if "$LUAJIT" benchmarks/stage4/regression.lua check "$base" "$cand" 0.1 > "$scratch/tput.log" 2>&1; then
    echo "expected throughput regression failure" >&2; exit 1
fi
grep -q "throughput regression" "$scratch/tput.log"
sed 's/passed=true/passed=false/' "$base" > "$cand"
if "$LUAJIT" benchmarks/stage4/regression.lua check "$base" "$cand" 0.1 > "$scratch/result.log" 2>&1; then
    echo "expected result failure" >&2; exit 1
fi
grep -q "did not pass" "$scratch/result.log"
sed 's/cached_max_error=0.000001/cached_max_error=1.0/' "$base" > "$cand"
if "$LUAJIT" benchmarks/stage4/regression.lua check "$base" "$cand" 0.1 > "$scratch/tol.log" 2>&1; then
    echo "expected tolerance failure" >&2; exit 1
fi
grep -q "exceeds tolerance" "$scratch/tol.log"
sed 's/ tolerance=0.00005//' "$base" > "$cand"
if "$LUAJIT" benchmarks/stage4/regression.lua check "$base" "$cand" 0.1 > "$scratch/missing_tol.log" 2>&1; then
    echo "expected missing tolerance failure" >&2; exit 1
fi
sed 's/tolerance=0.00005/tolerance=0.01/' "$base" > "$cand"
if "$LUAJIT" benchmarks/stage4/regression.lua check "$base" "$cand" 0.1 > "$scratch/widened.log" 2>&1; then
    echo "expected widened tolerance failure" >&2; exit 1
fi
grep -q "fixed correctness bound" "$scratch/widened.log"
sed 's/ decode_max_error=0.000002//' "$base" > "$cand"
if "$LUAJIT" benchmarks/stage4/regression.lua check "$base" "$cand" 0.1 > "$scratch/missing_metric.log" 2>&1; then
    echo "expected missing metric failure" >&2; exit 1
fi
grep -q "missing" "$scratch/missing_metric.log"
sed 's/config=width:4,heads:2/config=width:8,heads:2/' "$base" > "$cand"
if "$LUAJIT" benchmarks/stage4/regression.lua check "$base" "$cand" 0.1 > "$scratch/identity.log" 2>&1; then
    echo "expected workload identity failure" >&2; exit 1
fi
grep -q "workload identity mismatch" "$scratch/identity.log"
sed 's/cached_max_error=0.000001/cached_max_error=nan/' "$base" > "$cand"
if "$LUAJIT" benchmarks/stage4/regression.lua check "$base" "$cand" 0.1 > "$scratch/nonfinite.log" 2>&1; then
    echo "expected non-finite failure" >&2; exit 1
fi
grep -q "non-finite" "$scratch/nonfinite.log"
sed 's/validation_initial=3.0 validation_final=2.0/validation_initial=foo validation_final=bar/' "$base" > "$cand"
if "$LUAJIT" benchmarks/stage4/regression.lua check "$base" "$cand" 0.1 > "$scratch/text_loss.log" 2>&1; then
    echo "expected text loss failure" >&2; exit 1
fi
grep -q "validation_initial must be a finite number" "$scratch/text_loss.log"
sed 's/forward=2.0/forward=-1.0/' "$base" > "$cand"
if "$LUAJIT" benchmarks/stage4/regression.lua check "$base" "$cand" 0.1 > "$scratch/negative_time.log" 2>&1; then
    echo "expected negative timing failure" >&2; exit 1
fi
grep -q "must be a nonnegative duration" "$scratch/negative_time.log"
sed 's/tokens_per_sec=1000/tokens_per_sec=0/' "$base" > "$cand"
if "$LUAJIT" benchmarks/stage4/regression.lua check "$base" "$cand" 0.1 > "$scratch/zero_throughput.log" 2>&1; then
    echo "expected zero throughput failure" >&2; exit 1
fi
grep -q "must be positive throughput" "$scratch/zero_throughput.log"
new="$scratch/new-accepted.log"
"$LUAJIT" benchmarks/stage4/regression.lua accept "$base" "$new" --confirm-accepted-change > "$scratch/accept.log"
cmp "$base" "$new"
if "$LUAJIT" benchmarks/stage4/regression.lua accept "$base" "$new" --confirm-accepted-change > "$scratch/reaccept.log" 2>&1; then
    echo "expected existing accepted path failure" >&2; exit 1
fi
grep -q "already exists" "$scratch/reaccept.log"
if "$LUAJIT" benchmarks/stage4/regression.lua accept "$base" "$scratch/unused.log" > "$scratch/noflag.log" 2>&1; then
    echo "expected confirmation flag failure" >&2; exit 1
fi
printf 'PASS Stage 4 regression checker correctness, timing/throughput guards, and accepted-path isolation\n'
