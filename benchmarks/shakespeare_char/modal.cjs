// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

const { spawnSync } = require("node:child_process");
const { readFileSync, mkdtempSync, rmSync } = require("node:fs");
const { createRequire } = require("node:module");
const { tmpdir } = require("node:os");
const path = require("node:path");

const root = path.resolve(__dirname, "../..");
const [mode, imageId, extra, label] = process.argv.slice(2);
const gpu = process.env.SNOWMOON_MODAL_GPU || "A10G";
const comparisons = ["compare", "compare-gelu", "compare-ops"];
const sourceComparisons = ["compare-pointwise", "compare-size-classes", "compare-gradient-lifetime", "compare-select-accumulation",
  "compare-attention-weights", "compare-layer-norm-stats", "compare-layer-norm-host", "compare-causal-softmax-512", "compare-long-attention"];
const trainingComparisons = ["compare-allocator", "compare-gradient-collection", "compare-select-slice", "compare-attention-dropout",
  "compare-single-use-backward", "compare-single-use-collections", "compare-attention-replay",
  "compare-attention-replay-collect", "compare-late-collection", "compare-gelu-replay", ...sourceComparisons];
const hostProfiles = ["compare-layer-norm-host", "compare-late-collection", "compare-gelu-replay"];
const tiledExperiment = mode === "tiled-attention"
  && ["gradient-tiles", "gradient-tiles-packed", "attention-operands", "attention-operands-padded", "attention-registers-verify",
    "attention-key-value", "attention-key-value-verify", "attention-phases", "attention-warp-pairs", "attention-tile-order",
    "attention-tile-order-1024", "attention-tile-order-verify", "attention-corrected-delta", "attention-corrected-delta-shared",
    "attention-corrected-delta-long", "attention-compensated-online", "attention-compensated-online-long"].includes(extra);
if (!["prepare", "baseline", "matched", "matched-step", "matched-long", "matched-throughput", "attention-reference", "project-replay", ...comparisons, ...trainingComparisons, "compare-bf16", "microbatch-sweep", "memory-attribution", "peak-memory", "flash-bridge", "tiled-attention", "verify", "pilot", "profile-ops"].includes(mode) || !/^im-[a-zA-Z0-9]+$/.test(imageId)
    || !["A10G", "T4", "L4"].includes(gpu) || ((comparisons.includes(mode) || sourceComparisons.includes(mode)) && !extra)
    || (mode === "prepare" && extra && extra !== "reuse-toolchain")
    || (mode === "matched-long" && extra && !/^[a-z0-9][a-z0-9-]{0,47}$/.test(extra))
    || (mode === "matched-step" && extra && extra !== "warmed")
    || (mode === "matched-throughput" && extra && !["index-checks", "current", "context-512"].includes(extra))
    || (mode === "attention-reference" && (gpu === "T4" || (extra && !["512", "1024", "training-1024"].includes(extra))))
    || (mode === "compare-long-attention" && gpu === "T4")
    || (mode === "tiled-attention" && extra && !tiledExperiment && !["verify", "row-sum", "row-sum-replay", "frozen", "context-512", "query-registers"].includes(extra))
    || (tiledExperiment && gpu === "T4")
    || (["profile-ops", "memory-attribution"].includes(mode) && extra && !/^[a-z0-9][a-z0-9-]{0,47}$/.test(extra))
    || (label && (!["compare-pointwise", "attention-reference"].includes(mode) || !/^[a-z0-9][a-z0-9-]{0,47}$/.test(label)))
    || (mode === "pilot" && !["4", "8", "16"].includes(extra))) {
  throw new Error("Usage: node benchmarks/shakespeare_char/modal.cjs MODE IMAGE_ID [BASELINE_ARCHIVE for comparisons, MICROBATCH for pilot, RUN_NAME for matched-long, LABEL for profile-ops or memory-attribution, reuse-toolchain for prepare, warmed for matched-step, index-checks/current/context-512 for matched-throughput, or 512/1024/training-1024 for attention-reference on A10G or L4] [LABEL for compare-pointwise or attention-reference]");
}
const archiveLabel = mode === "profile-ops" && extra ? `profile-${extra}` : mode;

function shell(command, args) {
  const result = spawnSync(command, args, { cwd: root, stdio: "inherit", env: { ...process.env, COPYFILE_DISABLE: "1" } });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`${command} exited with status ${result.status}`);
}

async function main() {
  const requireSDK = createRequire(path.join(root, "build/modal/package.json"));
  const { ModalClient } = requireSDK("modal");
  const modal = new ModalClient();
  let sandbox, stopPromise, directory, interrupted = false;
  const stop = () => sandbox && (stopPromise ??= sandbox.terminate({ wait: true }));
  const interrupt = () => { interrupted = true; stop()?.catch(() => {}); };
  process.on("SIGINT", interrupt);
  process.on("SIGTERM", interrupt);

  try {
    const app = await modal.apps.fromName("snowmoon-cuda-check", { createIfMissing: true });
    const image = await modal.images.fromId(imageId);
    if (mode === "prepare") {
      const source = ["libtorch.cpp", "reference_matmul.h", "reference_cuda.cu"].map(file =>
        `RUN printf '%s' '${readFileSync(path.join(__dirname, file)).toString("base64")}' | base64 -d > /tmp/${file}`);
      const compilerImage = extra === "reuse-toolchain" ? image : await image.dockerfileCommands([
        "RUN apt-get update && apt-get install -y --no-install-recommends cuda-cudart-dev-12-6 cuda-nvcc-12-6 libcublas-dev-12-6 && rm -rf /var/lib/apt/lists/*",
      ]).build(app);
      const built = await compilerImage.dockerfileCommands([
        ...source,
        "RUN /usr/local/cuda/bin/nvcc -std=c++17 -O2 -gencode arch=compute_75,code=compute_75 -gencode arch=compute_86,code=sm_86 -c /tmp/reference_cuda.cu -o /tmp/reference_cuda.o",
        "RUN g++ -std=c++17 -O2 -I/usr/local/cuda/include -I/opt/libtorch/include -I/opt/libtorch/include/torch/csrc/api/include /tmp/libtorch.cpp /tmp/reference_cuda.o -L/opt/libtorch/lib -L/usr/local/cuda/lib64 -Wl,-rpath,/opt/libtorch/lib -Wl,--allow-shlib-undefined -Wl,--no-as-needed -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -lcublas -lcudart -o /opt/shakespeare-char",
      ]).build(app);
      console.log(`Benchmark image ready: ${built.imageId}`);
      return;
    }
    directory = mkdtempSync(path.join(tmpdir(), "snowmoon-char-"));
    const archive = path.join(directory, "candidate.tar.gz");
    const output = path.join(root, "build/release-checks");
    const fixtures = mode === "tiled-attention" && ["query-registers", "attention-corrected-delta", "attention-corrected-delta-shared",
      "attention-compensated-online"].includes(extra)
      ? path.join(output, "shakespeare-char-tiled-attention-frozen.tar.gz") : null;
    if (fixtures) shell("test", ["-s", fixtures]);
    shell("mkdir", ["-p", output]);
    const sources = hostProfiles.includes(mode) ? [
      "snowmoon.lua", "snowmoon", "third-party/luajit.commit", "build/tiny-shakespeare.txt",
      "tests/check.lua", "tests/nn/layer_norm_test.lua", "examples/cli.lua", "examples/data_fingerprint.lua", "examples/run_settings.lua",
      "examples/training_checkpoint.lua", "examples/tiny_gpt/shakespeare_char.lua",
      "examples/tiny_gpt/shakespeare_char_training.lua", "examples/tiny_gpt/shakespeare_char_model.lua",
      "examples/tiny_gpt/shakespeare_checkpoint.lua",
      "examples/tiny_gpt/shakespeare_data.lua", "benchmarks/shakespeare_char/compare_training.sh",
      "benchmarks/shakespeare_char/operation_profile.lua", "benchmarks/shakespeare_char/nvtx.c",
      ...(mode === "compare-gelu-replay" ? ["benchmarks/shakespeare_char/gelu_replay.lua"] : []),
    ] : mode === "matched-throughput" && extra === "context-512" ? [
      "snowmoon.lua", "snowmoon", "third-party/luajit.commit", "build/tiny-shakespeare.txt",
      "examples/cli.lua", "examples/data_fingerprint.lua", "examples/run_settings.lua", "examples/training_checkpoint.lua",
      "examples/tiny_gpt/shakespeare_char.lua", "examples/tiny_gpt/shakespeare_char_training.lua",
      "examples/tiny_gpt/shakespeare_char_model.lua", "examples/tiny_gpt/shakespeare_data.lua",
      "examples/tiny_gpt/shakespeare_checkpoint.lua",
      "benchmarks/shakespeare_char/matched_throughput.sh", "benchmarks/shakespeare_char/fixture.lua",
      "benchmarks/shakespeare_char/compare_losses.lua",
    ] : ["Makefile", "snowmoon.lua", "snowmoon", "tests", "examples", "third-party/luajit.commit",
      "benchmarks/shakespeare_char", "benchmarks/replay.lua", "build/tiny-shakespeare.txt"];
    shell("tar", ["--no-xattrs", "-czf", archive, ...sources]);
    if (interrupted) return;
    const lifetime = hostProfiles.includes(mode) ? 105
      : mode === "attention-reference" ? (extra === "training-1024" ? 85 : extra === "1024" ? 160 : 145)
      : mode === "compare-causal-softmax-512" ? 160
      : mode === "compare-long-attention" ? 145
      : mode === "matched-throughput" && extra === "context-512" ? 120
      : mode === "matched-throughput" && extra === "current" ? 155
      : mode === "tiled-attention" && extra === "frozen" ? 330
      : mode === "tiled-attention" && ["attention-corrected-delta-shared", "attention-compensated-online"].includes(extra) ? 180
      : mode === "tiled-attention" && extra === "attention-compensated-online-long" ? 225
      : tiledExperiment ? (extra === "attention-tile-order-1024" ? 95
        : extra.startsWith("attention-operands") || ["attention-key-value", "attention-phases", "attention-tile-order", "attention-corrected-delta"].includes(extra) ? 185 : 145)
      : trainingComparisons.includes(mode) || (mode === "tiled-attention" && extra) ? 220
      : ({ "matched-step": 120, "peak-memory": 120, "matched-long": 360, "matched-throughput": 330,
        "compare-bf16": 230, "microbatch-sweep": 220, "project-replay": 230 })[mode] ?? 170;
    const volumes = {};
    if (mode === "matched-long" && extra) {
      const checkpoints = await modal.volumes.fromName("snowmoon-shakespeare-checkpoints", { version: 2 });
      volumes["/checkpoints"] = checkpoints.withMountOptions({ readOnly: true, subPath: extra });
    }
    sandbox = await modal.sandboxes.create(app, image, {
      gpu, runtime: "gvisor", blockNetwork: true, timeoutMs: lifetime * 1_000, command: ["sleep", String(lifetime)], volumes,
    });
    console.log(`Modal sandbox: ${sandbox.sandboxId}`);
    if (interrupted) return;
    await sandbox.filesystem.copyFromLocal(archive, "/tmp/char-candidate.tar.gz");
    if (fixtures) await sandbox.filesystem.writeBytes(readFileSync(fixtures), "/tmp/char-attention-fixtures.tar.gz");
    if (comparisons.includes(mode) || sourceComparisons.includes(mode)) {
      await sandbox.filesystem.copyFromLocal(path.resolve(extra), "/tmp/char-baseline.tar.gz");
    }
    if (interrupted) return;

    const execution = await sandbox.exec(["timeout", "--kill-after=5s", `${lifetime - 25}s`, "sh", "-eu", "-c", `
      export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1
      work=$(mktemp -d)
      cd "$work"
      tar -xzf /tmp/char-candidate.tar.gz
      pinned="/opt/snowmoon/build/luajit/$(cat third-party/luajit.commit)"
      runner="$pinned/install/bin/luajit"
      run() { "$runner" examples/tiny_gpt/shakespeare_char.lua build/tiny-shakespeare.txt "$1" cuda "$2" 2; }
      build_nvtx() {
        header=$(find /usr/local/cuda-12.6 -path '*/nvtx3/nvToolsExt.h' -print -quit)
        test -n "$header"
        gcc -O2 -shared -fPIC -I"$(dirname "$(dirname "$header")")" benchmarks/shakespeare_char/nvtx.c -ldl -o libsnowmoon-nvtx.so
      }
      profile_operations() {
        build_nvtx
        SNOWMOON_CHAR_PROFILE=1 SNOWMOON_CHAR_OP_PROFILE="$work/libsnowmoon-nvtx.so" \
          nsys profile --trace=cuda,nvtx --sample=none --cpuctxsw=none --capture-range=cudaProfilerApi \
          --capture-range-end=stop -o profile "$runner" examples/tiny_gpt/shakespeare_char.lua build/tiny-shakespeare.txt 3 cuda 8 2
        nsys export --type=sqlite --output=profile.sqlite profile.nsys-rep
      }
      if [ "$1" = profile-ops ]; then
        profile_operations
      elif [ "$1" = compare-long-attention ]; then
        sh benchmarks/shakespeare_char/long_attention_benchmark.sh "$runner" /tmp/char-baseline.tar.gz
      elif [ "$3" = training-comparison ]; then
        case "$1" in compare-layer-norm-host|compare-late-collection|compare-gelu-replay) build_nvtx ;; esac
        sh benchmarks/shakespeare_char/compare_training.sh "$runner" "$1" /tmp/char-baseline.tar.gz
      elif [ "$1" = flash-bridge ]; then
        sh benchmarks/shakespeare_char/flash_comparison.sh "$runner"
      elif [ "$1" = tiled-attention ]; then
        sh benchmarks/shakespeare_char/tiled_attention.sh "$runner" "$2"
      elif [ "$1" = matched-throughput ]; then
        sh benchmarks/shakespeare_char/matched_throughput.sh "$runner" "$2"
      elif [ "$1" = attention-reference ]; then
        sh benchmarks/shakespeare_char/attention_benchmark.sh "$runner" "$2"
      elif [ "$1" = project-replay ]; then
        sh benchmarks/shakespeare_char/project_replay.sh "$runner"
      elif [ "$1" = microbatch-sweep ]; then
        sh benchmarks/shakespeare_char/microbatch_sweep.sh "$runner"
      elif [ "$1" = peak-memory ]; then
        corpus=build/tiny-shakespeare.txt
        SNOWMOON_CHAR_MATMUL=bfloat16 SNOWMOON_CHAR_REPORT_EACH=1 \
          "$runner" examples/tiny_gpt/shakespeare_char.lua "$corpus" 32 cuda 8 8 > control.log
        "$runner" benchmarks/shakespeare_char/peak_memory.lua "$corpus" > peak.log
        awk '/^Validation / {print $1, $2, $5} /^Step / {print}' control.log > control.trace
        awk '/^Validation / {print $1, $2, $5} /^Step / {print}' peak.log > peak.trace
        cmp control.trace peak.trace
        awk '/^Training /' control.log
        awk '/^Peak |^Origin |^PASS /' peak.log
        echo 'PASS instrumented losses and gradient norms match the control'
        tar -czf /tmp/char-peak-memory.tar.gz control.log peak.log
      elif [ "$1" = memory-attribution ]; then
        corpus=build/tiny-shakespeare.txt
        SNOWMOON_CHAR_MATMUL=bfloat16 SNOWMOON_CHAR_REPORT_EACH=1 \
          "$runner" examples/tiny_gpt/shakespeare_char.lua "$corpus" 4 cuda 8 8 > snowmoon.log
        "$runner" benchmarks/shakespeare_char/fixture.lua "$corpus" fixture.bin 4 8
        /opt/shakespeare-char fixture.bin 4 8 8 dropout bfloat16 > libtorch.log
        "$runner" benchmarks/shakespeare_char/compare_losses.lua libtorch.log snowmoon.log 4
        awk '$1 == "Step" && $2 == "4/4" {train=$5} $1 == "Validation" && $2 == 4 {validation=$5}
          END{print "Result | 4 | " train " | " validation}' snowmoon.log > control.result
        for variant in scheduled collect; do
          "$runner" benchmarks/shakespeare_char/memory_attribution.lua "$corpus" "$variant" > "$variant.log"
          awk '/^Result /' "$variant.log" > "$variant.result"
          cmp control.result "$variant.result"
          cat "$variant.log"
        done
        awk '/^Training /' snowmoon.log libtorch.log
        tar -czf /tmp/char-memory-attribution.tar.gz ./*.log
      elif [ "$1" = compare-bf16 ]; then
        "$runner" tests/backend/cuda/matmul_test.lua
        SNOWMOON_CHAR_MATMUL=bfloat16 sh tests/training/shakespeare_char.sh "$runner" cuda
        export SNOWMOON_CHAR_REPORT_EACH=1
        SNOWMOON_CHAR_MATMUL=float32 run 128 8 > fp32-1.log
        SNOWMOON_CHAR_MATMUL=bfloat16 run 128 8 > bf16-1.log
        SNOWMOON_CHAR_MATMUL=bfloat16 run 128 8 > bf16-2.log
        SNOWMOON_CHAR_MATMUL=float32 run 128 8 > fp32-2.log
        for log in fp32-1 bf16-1 bf16-2 fp32-2; do
          echo "$log"
          awk '$1 == "Training" || $1 == "Validation"' "$log.log"
        done
        for pair in 1 2; do
          "$runner" benchmarks/shakespeare_char/compare_losses.lua "fp32-$pair.log" "bf16-$pair.log" 128
        done
        SNOWMOON_CHAR_MATMUL=bfloat16 profile_operations
      elif [ "$1" = compare-gelu ] || [ "$1" = compare-ops ]; then
        mkdir before
        tar -xzf /tmp/char-baseline.tar.gz -C before
        export SNOWMOON_CHAR_REPORT_EACH=1
        (cd before && run 32 8) > before-1.log
        run 32 8 > after-1.log
        run 32 8 > after-2.log
        (cd before && run 32 8) > before-2.log
        for log in before-1 after-1 after-2 before-2; do
          echo "$log"
          awk '$1 == "Training" || $1 == "Validation"' "$log.log"
        done
        for pair in 1 2; do
          "$runner" benchmarks/shakespeare_char/compare_losses.lua "before-$pair.log" "after-$pair.log" 32
        done
        profile_operations
      elif [ "$1" = verify ]; then
        make -s test-cuda-compile test-cuda LUAJIT_BUILD="$pinned" LUAJIT="$runner"
      elif [ "$1" = pilot ]; then
        "$runner" examples/tiny_gpt/shakespeare_char.lua build/tiny-shakespeare.txt 32 cuda "$2" 200
      elif [ "$1" = matched ]; then
        "$runner" benchmarks/shakespeare_char/fixture.lua build/tiny-shakespeare.txt fixture.bin 4 2
        /opt/shakespeare-char fixture.bin 4 8 2 > libtorch.log
        cat libtorch.log
        SNOWMOON_CHAR_DROPOUT=0 SNOWMOON_CHAR_REPORT_EACH=1 run 4 8 > snowmoon.log
        cat snowmoon.log
        "$runner" benchmarks/shakespeare_char/compare_losses.lua libtorch.log snowmoon.log
      elif [ "$1" = matched-step ]; then
        corpus=build/tiny-shakespeare.txt
        matched_step() {
          steps=$1
          shift
          "$runner" benchmarks/shakespeare_char/fixture.lua "$corpus" fixture.bin "$steps" 1
          SNOWMOON_CHAR_STEP_SNAPSHOT=step.bin /opt/shakespeare-char fixture.bin "$steps" 8 1 "$@" > libtorch.log
          cat libtorch.log
          result=0
          "$runner" benchmarks/shakespeare_char/compare_step.lua "$corpus" fixture.bin step.bin libtorch.log "$steps" "$@" > snowmoon.log 2>&1 || result=$?
          cat snowmoon.log
          if [ "$result" -ne 0 ]; then
            tar -cf /tmp/char-matched-step-failure.tar "$corpus" libtorch.log snowmoon.log fixture.bin step.bin
            return "$result"
          fi
        }
        matched_step 1
        if [ "$2" = warmed ]; then matched_step 4 dropout; fi
      elif [ "$1" = matched-long ]; then
        if [ -n "$2" ]; then
          echo 'Re-evaluate the completed checkpoint in LibTorch'
          "$runner" benchmarks/shakespeare_char/fixture.lua build/tiny-shakespeare.txt final.bin 0 200 /checkpoints/latest.chk
          /opt/shakespeare-char final.bin 0 8 200 > final-libtorch.log
          cat final-libtorch.log
          sed 's/^Validation 5000 /Validation 0 /' /checkpoints/completed.txt > final-snowmoon.log
          "$runner" benchmarks/shakespeare_char/compare_losses.lua final-libtorch.log final-snowmoon.log 0
        fi
        "$runner" benchmarks/shakespeare_char/fixture.lua build/tiny-shakespeare.txt fixture.bin 250 8
        /opt/shakespeare-char fixture.bin 250 8 8 dropout > libtorch.log
        cat libtorch.log
        SNOWMOON_CHAR_REPORT_EACH=1 "$runner" examples/tiny_gpt/shakespeare_char.lua build/tiny-shakespeare.txt 250 cuda 8 8 > snowmoon.log
        cat snowmoon.log
        "$runner" benchmarks/shakespeare_char/compare_losses.lua libtorch.log snowmoon.log 250
      elif [ "$1" = baseline ]; then
        sh tests/training/shakespeare_char.sh "$runner" cuda
        for microbatch in 4 8 16; do
          echo "Sweep microbatch $microbatch"
          run 4 "$microbatch"
        done
        SNOWMOON_CHAR_PROFILE=1 nsys profile --trace=cuda --sample=none --cpuctxsw=none \
          --capture-range=cudaProfilerApi --capture-range-end=stop -o profile \
          "$runner" examples/tiny_gpt/shakespeare_char.lua build/tiny-shakespeare.txt 3 cuda 8 2
        nsys export --type=sqlite --output=profile.sqlite profile.nsys-rep
      else
        mkdir before
        tar -xzf /tmp/char-baseline.tar.gz -C before
        echo 'Baseline first'
        (cd before && run 5 8)
        echo 'Candidate first'
        run 5 8
        echo 'Candidate repeat'
        run 5 8
        echo 'Baseline repeat'
        (cd before && run 5 8)
        for microbatch in 4 8 16; do
          echo "Candidate sweep microbatch $microbatch"
          run 4 "$microbatch"
        done
        SNOWMOON_CHAR_PROFILE=1 nsys profile --trace=cuda --sample=none --cpuctxsw=none \
          --capture-range=cudaProfilerApi --capture-range-end=stop -o profile \
          "$runner" examples/tiny_gpt/shakespeare_char.lua build/tiny-shakespeare.txt 3 cuda 8 2
        nsys export --type=sqlite --output=profile.sqlite profile.nsys-rep
        echo 'Full-size checkpoint replay, microbatch 8'
        export SNOWMOON_CHAR_REPORT_EACH=1
        "$runner" examples/tiny_gpt/shakespeare_char.lua build/tiny-shakespeare.txt 2 cuda 8 1 uninterrupted.chk > uninterrupted.log
        "$runner" examples/tiny_gpt/shakespeare_char.lua build/tiny-shakespeare.txt 1 cuda 8 1 first.chk > first.log
        "$runner" examples/tiny_gpt/shakespeare_char.lua build/tiny-shakespeare.txt 2 cuda 8 1 resumed.chk first.chk > resumed.log
        cmp uninterrupted.chk resumed.chk
        update_two() { awk '($1 == "Step" && $2 == "2/2") || ($1 == "Validation" && $2 == 2)' "$1" | cut -d '|' -f 1,2; }
        update_two uninterrupted.log > uninterrupted.losses
        update_two resumed.log > resumed.losses
        cmp uninterrupted.losses resumed.losses
        cat resumed.losses
        echo 'PASS full-size CUDA checkpoint replay of losses, parameters, and both AdamW states'
      fi
      case "$1" in
        baseline|compare|profile-ops|compare-gelu|compare-ops|compare-bf16)
          tar -czf /tmp/char-profile.tar.gz profile.nsys-rep profile.sqlite ;;
      esac
    `, "sh", mode, extra ?? "", trainingComparisons.includes(mode) ? "training-comparison" : ""]);
    const [, , code] = await Promise.all([
      execution.stdout.pipeTo(new WritableStream({ write: (chunk) => process.stdout.write(chunk) })),
      execution.stderr.pipeTo(new WritableStream({ write: (chunk) => process.stderr.write(chunk) })),
      execution.wait(),
    ]);
    if (mode === "attention-reference" || mode === "compare-long-attention") {
      const reference = mode === "attention-reference";
      const result = reference ? `attention-reference-${extra || "512"}` : "long-attention-comparison";
      const remote = reference ? "attention-reference" : "long-attention";
      const suffix = label ? `-${label}` : "";
      const results = path.join(output, `shakespeare-char-${result}${suffix}.tar.gz`);
      try {
        await sandbox.filesystem.copyToLocal(`/tmp/char-${remote}.tar.gz`, results);
        console.log(`Saved comparison: ${results}`);
      } catch (error) {
        if (code === 0) throw error;
      }
    }
    if (code !== 0 && mode === "matched-step") {
      const results = path.join(output, `shakespeare-char-matched-step-${sandbox.sandboxId}-failure.tar`);
      try {
        await sandbox.filesystem.copyToLocal("/tmp/char-matched-step-failure.tar", results);
        console.log(`Saved failing replay: ${results}`);
      } catch (error) {
        console.error(`Could not save failing replay: ${error.message}`);
      }
    }
    if (code !== 0 && mode !== "tiled-attention") throw new Error(`Benchmark exited with status ${code}`);
    if (mode === "matched-throughput") {
      const suffix = extra ? `-${extra}` : "";
      const results = path.join(output, `shakespeare-char-matched-throughput${suffix}.tar.gz`);
      await sandbox.filesystem.copyToLocal("/tmp/char-throughput.tar.gz", results);
      console.log(`Saved comparison: ${results}`);
    }
    if (mode === "microbatch-sweep") {
      const results = path.join(output, "shakespeare-char-microbatch-sweep.tar.gz");
      await sandbox.filesystem.copyToLocal("/tmp/char-microbatch-sweep.tar.gz", results);
      console.log(`Saved sweep: ${results}`);
    }
    if (mode === "memory-attribution") {
      const suffix = extra ? `-${extra}` : "";
      const results = path.join(output, `shakespeare-char-memory-attribution${suffix}.tar.gz`);
      await sandbox.filesystem.copyToLocal("/tmp/char-memory-attribution.tar.gz", results);
      console.log(`Saved memory attribution: ${results}`);
    }
    if (mode === "peak-memory") {
      const results = path.join(output, "shakespeare-char-peak-memory.tar.gz");
      await sandbox.filesystem.copyToLocal("/tmp/char-peak-memory.tar.gz", results);
      console.log(`Saved peak memory report: ${results}`);
    }
    if (mode === "project-replay") {
      const results = path.join(output, "shakespeare-char-project-replay.tar.gz");
      await sandbox.filesystem.copyToLocal("/tmp/char-project-replay.tar.gz", results);
      console.log(`Saved project logs: ${results}`);
    }
    if (mode === "flash-bridge" || mode === "tiled-attention") {
      const suffix = mode === "tiled-attention" && extra ? `-${extra}` : "";
      const results = path.join(output, `shakespeare-char-${mode}${suffix}.tar.gz`);
      try {
        await sandbox.filesystem.copyToLocal(`/tmp/char-${mode}.tar.gz`, results);
        console.log(`Saved tiled attention comparison: ${results}`);
      } catch (error) {
        if (code === 0) throw error;
      }
      if (code !== 0) throw new Error(`Benchmark exited with status ${code}`);
    }
    if (trainingComparisons.includes(mode) && mode !== "compare-long-attention") {
      const experiment = mode.slice("compare-".length);
      const suffix = label ? `-${label}` : "";
      const results = path.join(output, `shakespeare-char-${experiment}-comparison${suffix}.tar.gz`);
      await sandbox.filesystem.copyToLocal(`/tmp/char-${experiment}.tar.gz`, results);
      console.log(`Saved comparison: ${results}`);
    }
    if (["baseline", ...comparisons, "profile-ops", "compare-bf16"].includes(mode)) {
      const profile = path.join(output, `shakespeare-char-${archiveLabel}-profile.tar.gz`);
      await sandbox.filesystem.copyToLocal("/tmp/char-profile.tar.gz", profile);
      console.log(`Saved profile: ${profile}`);
      if (mode === "baseline") shell("cp", [archive, path.join(output, "shakespeare-char-baseline-source.tar.gz")]);
      if (mode === "profile-ops") shell("cp", [archive, path.join(output, `shakespeare-char-${archiveLabel}-source.tar.gz`)]);
    }
  } finally {
    process.off("SIGINT", interrupt);
    process.off("SIGTERM", interrupt);
    try {
      await stop();
      if (sandbox) console.log(`Stopped sandbox: ${sandbox.sandboxId}`);
    } finally {
      modal.close();
      if (directory) rmSync(directory, { force: true, recursive: true });
    }
  }
}

main().catch(error => { console.error(error.message); process.exitCode = 1; });
