const { spawnSync } = require("node:child_process");
const { readFileSync } = require("node:fs");
const { createRequire } = require("node:module");
const path = require("node:path");

const root = path.resolve(__dirname, "..");
const baseImage = "nvidia/cuda:12.6.3-runtime-ubuntu22.04";
const gpu = "L4";

async function prepareImage(modal, app, archive, gpt, kws, cancelled) {
  const commands = [
    "RUN apt-get update && apt-get install -y --no-install-recommends ca-certificates git make gcc libc6-dev && rm -rf /var/lib/apt/lists/*",
    "WORKDIR /opt/snowmoon",
    `RUN printf '%s' '${archive.toString("base64")}' | base64 -d | tar -xzf -`,
    "RUN make -j2 test-ml test-cuda-compile",
  ];
  if (gpt || kws) {
    commands.push("RUN apt-get update && apt-get install -y --no-install-recommends curl && rm -rf /var/lib/apt/lists/*");
  }
  if (gpt) commands.push("RUN make -s tiny-gpt GPT_STEPS=4 GPT_DEVICE=cpu");
  if (kws) {
    commands.push("RUN make -s kws-features && rm -r build/speech-commands/train build/speech-commands/test build/speech-commands/*.tar.gz");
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
  const verify = mode === "--verify-cuda";
  const reuse = benchmark || verify;
  const imageId = process.argv[3];
  const action = reuse ? "--run" : gpt || kws ? mode.slice(0, -4) : mode;
  const lifetimeMs = benchmark ? 120_000 : 90_000;
  const commandTimeout = benchmark ? "105s" : "75s";
  if (reuse ? process.argv.length !== 4 || !/^im-[A-Za-z0-9]+$/.test(imageId)
                : process.argv.length > 3 || !["--plan", "--prepare", "--run"].includes(action)) {
    throw new Error("Usage: node examples/modal_cuda.cjs [--plan|--prepare|--run][-gpt|-kws] or [--run-kws-benchmark|--verify-cuda] IMAGE_ID");
  }
  let archive;
  if (!benchmark) {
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
    if (action === "--prepare") return;

    const workload = benchmark ? ["kws", "KWS_STEPS=3072", "KWS_DEVICE=cuda", "KWS_EVAL=test"]
      : kws ? ["test-cuda", "kws", "KWS_STEPS=128", "KWS_DEVICE=cuda", "KWS_EVAL=validation"]
      : gpt ? ["tiny-gpt", "GPT_STEPS=128", "GPT_DEVICE=cuda"] : ["test-cuda"];
    const command = verify ? ["sh", "-eu", "-c", `
      scratch=$(mktemp -d)
      printf '%s' "$1" | base64 -d | tar -xzf - -C "$scratch"
      cd "$scratch"
      runner="/opt/snowmoon/build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"
      "$runner" tests/cuda_compile.lua
      "$runner" tests/cuda.lua
    `, "snowmoon-cuda-check", archive.toString("base64")] : ["make", "-s", ...workload];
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
