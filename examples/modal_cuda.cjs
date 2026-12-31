// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

const { spawnSync } = require("node:child_process");
const { mkdirSync, mkdtempSync, readFileSync } = require("node:fs");
const { createRequire } = require("node:module");
const path = require("node:path");

const root = path.resolve(__dirname, "..");
const baseImage = "nvidia/cuda:12.6.3-runtime-ubuntu22.04";
const gpu = process.env.SNOWMOON_MODAL_GPU || "L4";

function archiveChunks(archive) {
  return archive.toString("base64").match(/.{1,60000}/g);
}

async function prepareImage(modal, app, archive, gpt, kws, cancelled) {
  const commands = [
    "RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git make gcc libc6-dev && rm -rf /var/lib/apt/lists/*",
    "WORKDIR /opt/snowmoon",
    ...archiveChunks(archive).map(chunk => `RUN printf '%s' '${chunk}' >> /tmp/snowmoon-archive.b64`),
    "RUN base64 -d /tmp/snowmoon-archive.b64 | tar -xzf - && rm /tmp/snowmoon-archive.b64",
    "RUN make -j2 test-ml test-cuda-compile",
  ];
  if (gpt || kws) {
    commands.push("RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*");
  }
  if (gpt) commands.push("RUN make -s tiny-gpt GPT_STEPS=4 GPT_DEVICE=cpu");
  if (kws) {
    commands.push("RUN apt-get update && apt-get install -y --no-install-recommends libopenblas0-pthread && rm -rf /var/lib/apt/lists/*");
    commands.push("RUN make -s kws-features && find build/speech-commands/train -mindepth 1 -maxdepth 1 -type d -exec rm -r {} + && rm build/speech-commands/*.tar.gz");
  }
  const builder = modal.images.fromRegistry(baseImage).dockerfileCommands(commands);
  for (let attempt = 1; ; attempt++) {
    try {
      return await builder.build(app);
    } catch (error) {
      const streamDropped = error instanceof Error && error.message.includes("/ImageJoinStreaming UNAVAILABLE");
      if (cancelled() || !streamDropped || attempt === 3) throw error;
      console.log("Modal image status disconnected. Reconnecting to the same CPU build.");
    }
  }
}

async function main() {
  const mode = process.argv[2] ?? "--plan";
  const gpt = mode.endsWith("-gpt");
  const kws = mode.endsWith("-kws");
  const benchmark = mode === "--run-kws-benchmark";
  const projectKws = mode === "--run-kws-project";
  const prepareKws = mode === "--prepare-kws";
  const verify = mode === "--verify-cuda";
  const verifyGpt = mode === "--verify-gpt";
  const gptSteps = process.env.SNOWMOON_GPT_VERIFY_STEPS || "4096";
  if (verifyGpt && !/^[1-9][0-9]*$/.test(gptSteps)) throw new Error("Expected a positive GPT verify step count");
  const verifyAllocator = mode === "--verify-allocator";
  const verifyLifetime = mode === "--verify-lifetime";
  const verifyLongLifetime = mode === "--verify-long-lifetime";
  const verifySoak = mode === "--verify-soak";
  const verifyTrim = mode === "--verify-trim";
  const verifyClean = mode === "--verify-clean";
  const verifyPerformance = mode === "--verify-performance";
  const verifyAsr = mode === "--verify-asr";
  const asrCheck = verifyAsr ? process.argv[5] ?? "verify" : "";
  const asrDeviceProfile = asrCheck === "device-profile";
  const asrProfile = asrCheck === "profile" || asrDeviceProfile;
  const asrPackedReplay = asrCheck === "packed-replay";
  const asrAlignmentReplay = asrCheck === "split-replay" || asrPackedReplay;
  const asrReplay = asrCheck === "device-replay" || asrAlignmentReplay;
  const alignmentVariants = asrPackedReplay ? ["split-1", "packed-1", "packed-2", "split-2"]
    : ["fused-1", "split-1", "split-2", "fused-2"];
  const asrVariants = asrDeviceProfile ? ["threaded-1", "device-1", "device-2", "threaded-2"]
    : ["lua-1", "native-1", "threaded-1", "threaded-2", "native-2", "lua-2"];
  const useArchive = verify || verifyGpt || verifyAllocator || verifyLifetime || verifyLongLifetime
    || verifySoak || verifyTrim || verifyClean || verifyPerformance;
  const reuse = benchmark || projectKws || prepareKws || useArchive || verifyAsr;
  const imageId = process.argv[3];
  const action = reuse ? "--run" : gpt || kws ? mode.slice(0, -4) : mode;
  const extended = verifyGpt || verifySoak || verifyLongLifetime || verifyClean || projectKws;
  const lifetimeMs = projectKws ? 480_000 : extended ? 300_000 : reuse ? 120_000 : 90_000;
  const commandTimeout = projectKws ? "450s" : extended ? "275s" : reuse ? "105s" : "75s";
  if (!["L4", "T4", "A10G"].includes(gpu)) throw new Error("Expected L4, T4, or A10G for SNOWMOON_MODAL_GPU");
  const expectedArguments = verifyAsr && process.argv[5] ? 6 : verifyAsr ? 5 : 4;
  if (reuse ? process.argv.length !== expectedArguments || !/^im-[A-Za-z0-9]+$/.test(imageId)
      || (verifyAsr && !["verify", "batch-split", "native", "profile", "device-profile", "device-replay", "split-replay", "packed-replay"].includes(asrCheck))
                : process.argv.length > 3 || !["--plan", "--prepare", "--run"].includes(action)) {
    throw new Error("Usage: node examples/modal_cuda.cjs [--plan|--prepare|--run][-gpt] or [--prepare-kws|--run-kws-benchmark|--run-kws-project|--verify-cuda|--verify-gpt|--verify-allocator|--verify-lifetime|--verify-long-lifetime|--verify-soak|--verify-trim|--verify-clean|--verify-performance] IMAGE_ID or --verify-asr IMAGE_ID FIXTURE_DIRECTORY [batch-split|native|profile|device-profile|device-replay|split-replay|packed-replay]");
  }
  let archive;
  if (verifyAsr || projectKws || prepareKws) {
    const fixture = asrReplay ? ["train.cache", "dev.cache", "initial.chk"] : ["batch.cache", "initial.chk"];
    const sources = verifyAsr ? ["Makefile", "native/cpu/ctc.c", "examples/asr", "benchmarks/asr", "benchmarks/clock.lua",
      "tests/reference.lua", "tests/check.lua", "tests/asr.lua", "-C",
      path.resolve(process.argv[4]), ...fixture] : ["examples/cli.lua", "examples/data_fingerprint.lua", "examples/kws",
      "benchmarks/kws/prepare_release.sh", "benchmarks/kws/restart.sh", "benchmarks/kws/project.lua"];
    const bundle = spawnSync("tar", ["--no-xattrs", "-czf", "-", "snowmoon.lua", "snowmoon", "third-party/luajit.commit",
      "examples/training_checkpoint.lua", ...sources],
    { cwd: root, maxBuffer: (asrReplay ? 96 : 8) * 1024 * 1024, env: { ...process.env, COPYFILE_DISABLE: "1" } });
    if (bundle.error) throw bundle.error;
    if (bundle.status !== 0) throw new Error(bundle.stderr.toString().trim());
    archive = bundle.stdout;
  } else if (!benchmark) {
    const preflight = spawnSync("make", ["-s", "test-ml", "cuda-bundle"], { cwd: root, stdio: "inherit" });
    if (preflight.error) throw preflight.error;
    if (preflight.status !== 0) throw new Error("Local CPU preflight failed");
    archive = readFileSync(path.join(root, "build/snowmoon-cuda.tar.gz"));
  }
  if (action === "--plan") {
    const workload = kws ? "CUDA verification and 128 Speech Commands training steps with validation"
      : gpt ? "128 tiny GPT steps with fixed held-out evaluation" : "CUDA verification suite";
    console.log(`Plan: ${workload}; CPU-prepared CUDA 12.6.3 image; ${archive.length}-byte source bundle; 1 ${gpu}; ${lifetimeMs / 1000}s maximum.`);
    return;
  }

  const requireSDK = createRequire(path.join(root, "build/modal/package.json"));
  const { ModalClient } = requireSDK("modal");
  const modal = new ModalClient();
  let sandbox, completed = false, cancelled = false, termination;
  function stop() {
    if (sandbox && !completed) {
      termination ??= sandbox.terminate({ wait: true });
      return termination;
    }
    return Promise.resolve();
  }
  function interrupt() {
    cancelled = true;
    stop().catch(() => {});
  }
  process.on("SIGINT", interrupt);
  process.on("SIGTERM", interrupt);

  try {
    const app = await modal.apps.fromName("snowmoon-cuda-check", { createIfMissing: true });
    const image = reuse ? await modal.images.fromId(imageId) : await prepareImage(modal, app, archive, gpt, kws,
      () => cancelled);
    if (cancelled) throw new Error("Cancelled before GPU allocation");
    console.log(`${reuse ? "Reusing prepared image" : "CPU image ready"}: ${image.imageId}`);
    if (prepareKws) {
      sandbox = await modal.sandboxes.create(app, image, {
        cpu: 4, timeoutMs: 900_000, command: ["sleep", "900"],
      });
      console.log(`Modal CPU preparation sandbox: ${sandbox.sandboxId}`);
      await sandbox.filesystem.writeBytes(archive, "/tmp/snowmoon-kws-source.tar.gz");
      const run = await sandbox.exec(["timeout", "--kill-after=5s", "720s", "sh", "-eu", "-c", `
        scratch=$(mktemp -d)
        trap 'rm -rf "$scratch" /tmp/snowmoon-kws-source.tar.gz' EXIT
        cd "$scratch"
        tar -xzf /tmp/snowmoon-kws-source.tar.gz
        runner="/opt/snowmoon/build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
        root=/opt/snowmoon/build/speech-commands
        sh benchmarks/kws/prepare_release.sh "$runner" "$root"
        find "$root/train" -mindepth 1 -maxdepth 1 -type d -exec rm -r {} +
        rm -f "$root"/*.tar.gz
        if ! ldconfig -p | grep 'libopenblas.so.0' >/dev/null; then
          apt-get update
          apt-get install -y --no-install-recommends libopenblas0-pthread
          apt-get clean
        fi
      `]);
      const [status] = await Promise.all([run.wait(),
        run.stdout.pipeTo(new WritableStream({ write: chunk => process.stdout.write(chunk) })),
        run.stderr.pipeTo(new WritableStream({ write: chunk => process.stderr.write(chunk) }))]);
      if (status !== 0) throw new Error(`Speech Commands cache preparation exited with status ${status}`);
      const prepared = await sandbox.snapshotFilesystem({ timeoutMs: 120_000 });
      console.log(`KWS release image ready: ${prepared.imageId}`);
      return;
    }
    if (action === "--prepare") return;

    if (verifyAsr || projectKws) {
      const asrReport = asrPackedReplay ? "asr-ctc-packed" : asrAlignmentReplay ? "asr-ctc-split" : asrReplay ? "asr-cuda-replay"
        : asrDeviceProfile ? "asr-device-ctc" : "asr-gpu-profile";
      const reports = path.join(root, "build/release-checks");
      if (projectKws) mkdirSync(reports, { recursive: true });
      const output = projectKws ? mkdtempSync(path.join(reports, "kws-project-"))
        : path.join(reports, `${asrReport}/${gpu.toLowerCase()}`);
      if (asrProfile || asrReplay) mkdirSync(output, { recursive: true });
      sandbox = await modal.sandboxes.create(app, image, {
        ...(asrProfile || asrReplay ? { cpu: 4, cpuLimit: 4 } : {}),
        gpu, runtime: "gvisor", blockNetwork: true, timeoutMs: lifetimeMs,
        command: ["sleep", String(lifetimeMs / 1000)],
      });
      console.log(`Modal sandbox: ${sandbox.sandboxId}`);
      if (cancelled) return;
      await sandbox.filesystem.writeBytes(archive, "/tmp/snowmoon-project.tar.gz");
      if (cancelled) return;
      const run = await sandbox.exec(["timeout", "--kill-after=5s", verifyAsr ? "75s" : commandTimeout, "sh", "-eu", "-c", `
        export NVIDIA_TF32_OVERRIDE=0
        scratch=$(mktemp -d)
        cd "$scratch"
        tar -xzf /tmp/snowmoon-project.tar.gz
        runner="/opt/snowmoon/build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
        if [ "$1" = --verify-asr ]; then
          check=$2
          if [ "$check" = device-replay ] || [ "$check" = split-replay ] || [ "$check" = packed-replay ]; then
            make -s ctc-native
            export SNOWMOON_CTC_CUDA=1 SNOWMOON_CTC_THREADS=4 SNOWMOON_CTC_LIB="$PWD/build/libsnowmoon_ctc.so"
            if [ "$check" != device-replay ]; then
              packed=0
              if [ "$check" = packed-replay ]; then packed=1; fi
              SNOWMOON_CTC_CUDA_SPLIT=1 SNOWMOON_CTC_CUDA_PACKED="$packed" "$runner" benchmarks/asr/verify_cuda_ctc.lua
              shift 2
              baseline=$1
              for variant do
                unset SNOWMOON_CTC_CUDA_SPLIT SNOWMOON_CTC_CUDA_PACKED
                case "$variant" in
                  split-*) export SNOWMOON_CTC_CUDA_SPLIT=1 ;;
                  packed-*) export SNOWMOON_CTC_CUDA_SPLIT=1 SNOWMOON_CTC_CUDA_PACKED=1 ;;
                esac
                printf 'Replay %s\n' "$variant"
                mkdir -p "/tmp/$variant"
                "$runner" benchmarks/asr/replay_cuda_ctc.lua . "/tmp/$variant"
                cmp "/tmp/$baseline/asr-cuda-validation.tsv" "/tmp/$variant/asr-cuda-validation.tsv"
              done
            else
              "$runner" benchmarks/asr/replay_cuda_ctc.lua . /tmp
            fi
            exit 0
          fi
          if [ "$check" = profile ] || [ "$check" = device-profile ]; then
            make -s ctc-native
            if [ "$check" = device-profile ]; then
              SNOWMOON_CTC_CUDA=1 "$runner" benchmarks/asr/verify_cuda_ctc.lua
              SNOWMOON_CTC_CUDA=1 "$runner" -e 'require("tests.asr")("cuda")'
              SNOWMOON_CTC_CUDA=1 "$runner" benchmarks/asr/frozen_step.lua verify . cuda device-alignment
            fi
            shift 2
            for variant do
              unset SNOWMOON_CTC_THREADS SNOWMOON_CTC_CUDA
              case "$variant" in
                native-*) export SNOWMOON_CTC_LIB="$PWD/build/libsnowmoon_ctc.so" ;;
                threaded-*) export SNOWMOON_CTC_LIB="$PWD/build/libsnowmoon_ctc.so" SNOWMOON_CTC_THREADS=4 ;;
                device-*) export SNOWMOON_CTC_CUDA=1; unset SNOWMOON_CTC_LIB ;;
                *) unset SNOWMOON_CTC_LIB ;;
              esac
              printf 'Profile %s\n' "$variant"
              "$runner" benchmarks/asr/profile_step.lua . "/tmp/$variant-stages.tsv" "/tmp/$variant-kernels.tsv" cuda "/tmp/$variant-step.tsv"
            done
            exit 0
          fi
          if [ "$check" = native ]; then
            make -s ctc-native
            export SNOWMOON_CTC_LIB="$PWD/build/libsnowmoon_ctc.so"
            check=verify
          fi
          "$runner" benchmarks/asr/frozen_step.lua "$check" . cuda
        else
          nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
          sh benchmarks/kws/restart.sh "$runner" /opt/snowmoon/build/speech-commands/features-v1 /tmp/kws-project cuda
          mkdir /tmp/kws-project/clips
          CUDA_VISIBLE_DEVICES='' OPENBLAS_NUM_THREADS=1 SNOWMOON_OPENBLAS=libopenblas.so.0 \
            "$runner" benchmarks/kws/project.lua /opt/snowmoon/build/speech-commands /tmp/kws-project
          tar -czf /tmp/kws-replay.tar.gz -C /tmp/kws-project predictions.tsv clips
        fi
      `, "sh", mode, asrCheck, ...(asrAlignmentReplay ? alignmentVariants : asrVariants)]);
      const [status] = await Promise.all([run.wait(),
        run.stdout.pipeTo(new WritableStream({ write: chunk => process.stdout.write(chunk) })),
        run.stderr.pipeTo(new WritableStream({ write: chunk => process.stderr.write(chunk) }))]);
      if (status !== 0) throw new Error(`${mode} exited with status ${status}`);
      if (asrReplay) {
        for (const variant of asrAlignmentReplay ? alignmentVariants : [""]) {
          const target = path.join(output, variant);
          mkdirSync(target, { recursive: true });
          for (const file of ["asr-cuda-updates.tsv", "asr-cuda-validation.tsv", "asr-cuda-memory.tsv"]) {
            await sandbox.filesystem.copyToLocal(path.posix.join("/tmp", variant, file), path.join(target, file));
          }
        }
        console.log(`Saved CUDA replay reports: ${output}`);
      }
      if (asrProfile) {
        for (const variant of asrVariants) {
          for (const kind of ["stages", "kernels", "step"]) {
            const file = `${variant}-${kind}.tsv`;
            await sandbox.filesystem.copyToLocal(`/tmp/${file}`, path.join(output, file));
          }
        }
        console.log(`Saved speech step timings: ${output}`);
      }
      if (projectKws) {
        for (const file of ["restart.chk", "kws.chk", "kws-test-logits.f32", "kws-test-logits.f32.json"]) {
          await sandbox.filesystem.copyToLocal(`/tmp/kws-project/${file}`, path.join(output, file));
        }
        await sandbox.filesystem.copyToLocal("/tmp/kws-replay.tar.gz", path.join(output, "kws-replay.tar.gz"));
        console.log(`Saved checkpoint and test logits: ${output}`);
      }
      return;
    }

    const workload = benchmark ? ["kws", "KWS_STEPS=3072", "KWS_DEVICE=cuda", "KWS_EVAL=test"]
      : kws ? ["test-cuda", "kws", "KWS_STEPS=128", "KWS_DEVICE=cuda", "KWS_EVAL=validation"]
      : gpt ? ["tiny-gpt", "GPT_STEPS=128", "GPT_DEVICE=cuda"] : ["test-cuda"];
    const command = useArchive ? ["sh", "-eu", "-c", `
      scratch=$(mktemp -d)
      trap 'rm -rf "$scratch"' EXIT
      mode=$1
      steps=$2
      shift 2
      printf '%s' "$@" | base64 -d | tar -xzf - -C "$scratch"
      cd "$scratch"
      runner="/opt/snowmoon/build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
      if [ "$mode" = --verify-gpt ]; then
        "$runner" examples/tiny_gpt/tiny_gpt.lua /opt/snowmoon/build/tiny-shakespeare.txt "$steps" cuda
      elif [ "$mode" = --verify-allocator ]; then
        "$runner" tests/training/gpt_allocator.lua cuda
      elif [ "$mode" = --verify-lifetime ]; then
        "$runner" tests/backend/cuda/gpt_update_test.lua
        "$runner" tests/training/gpt_allocator.lua cuda 1000 200 reload
      elif [ "$mode" = --verify-long-lifetime ]; then
        "$runner" tests/training/gpt_allocator.lua cuda 1000 200 reload 300
      elif [ "$mode" = --verify-soak ]; then
        "$runner" tests/training/gpt_allocator.lua cuda 10000 7500 soak
      elif [ "$mode" = --verify-trim ]; then
        "$runner" tests/backend/cuda/allocator_integration_test.lua
        "$runner" tests/training/gpt_allocator.lua cuda 1000 200 reload
        "$runner" tests/training/gpt_allocator.lua cuda 1000 200 trim
      elif [ "$mode" = --verify-clean ]; then
        revision=$(cat third-party/luajit.commit)
        source="build/luajit/$revision/source"
        mkdir -p "$source"
        git -C "$source" init -q
        git -C "$source" fetch -q --no-tags "/opt/snowmoon/$source" "$revision"
        make -s -j2 luajit
        runner="$scratch/build/luajit/$revision/install/bin/luajit"
        "$runner" -v
        make -s test test-cuda-compile test-cuda
        mkdir "$scratch/library" "$scratch/consumer"
        cp -R snowmoon.lua snowmoon "$scratch/library/"
        cp examples/quickstart.lua "$scratch/consumer/"
        cd "$scratch/consumer"
        LUA_PATH="$scratch/library/?.lua" LUA_CPATH= "$runner" quickstart.lua cpu
        LUA_PATH="$scratch/library/?.lua" LUA_CPATH= "$runner" quickstart.lua cuda
      else
        if [ "$mode" = --verify-performance ]; then
          for run in 1 2 3; do
            "$runner" tests/performance.lua '' cuda >> performance-samples.txt
          done
          echo 'CUDA performance samples (ms)'
          cat performance-samples.txt
          for name in matmul_128_cuda_ms softmax_64x128_cuda_ms tiny_gpt_training_cuda_ms; do
            awk -v name="$name" '$1 == name' performance-samples.txt | sort -k2,2n | sed -n '2p'
          done > performance-baseline.txt
          echo 'CUDA performance baseline (ms)'
          cat performance-baseline.txt
          echo 'CUDA performance repeat (ms)'
          "$runner" tests/performance.lua performance-baseline.txt cuda
        fi
        "$runner" tests/backend/cuda/compiler_integration_test.lua
        "$runner" tests/cuda.lua
        "$runner" tests/backend/cuda/allocator_integration_test.lua
        "$runner" tests/core/dtype_reference.lua cuda
        "$runner" tests/fuzz.lua 4 16 9137 cuda
        "$runner" tests/backend/cuda/gpt_update_test.lua
        "$runner" tests/gpt_reference.lua cuda
        "$runner" tests/checkpoint/integration_test.lua cuda
        "$runner" tests/stability.lua cuda
      fi
    `, "snowmoon-cuda-check", mode, gptSteps, ...archiveChunks(archive)] : ["make", "-s", ...workload];
    sandbox = await modal.sandboxes.create(app, image, {
      gpu, runtime: "gvisor", timeoutMs: lifetimeMs, workdir: "/opt/snowmoon", blockNetwork: true,
      command: ["timeout", "--kill-after=5s", commandTimeout, ...command],
    });
    console.log(`Modal sandbox: ${sandbox.sandboxId}`);
    if (cancelled) throw new Error("Cancelled before CUDA verification");
    const [status, output, errors] = await Promise.all([sandbox.wait(), sandbox.stdout.readText(), sandbox.stderr.readText()]);
    completed = true;
    process.stdout.write(output);
    process.stderr.write(errors);
    if (status !== 0) throw new Error(`Modal workload exited with status ${status}`);
  } finally {
    try {
      await stop();
      if ((verifyAsr || projectKws) && sandbox) console.log(`Stopped sandbox: ${sandbox.sandboxId}`);
    } finally {
      process.off("SIGINT", interrupt);
      process.off("SIGTERM", interrupt);
      modal.close();
    }
  }
}

main().catch((error) => {
  console.error(error.message);
  process.exitCode = 1;
});
