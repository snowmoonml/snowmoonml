// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

const { spawnSync } = require("node:child_process");
const { mkdtempSync, readFileSync, rmSync } = require("node:fs");
const { createRequire } = require("node:module");
const { tmpdir } = require("node:os");
const path = require("node:path");

const [mode, imageId, runName] = process.argv.slice(2);
if (!["rehearse", "finish", "convergence"].includes(mode) || !/^im-[a-zA-Z0-9]+$/.test(imageId)
    || !/^[a-z0-9][a-z0-9-]{0,47}$/.test(runName || "")) {
  throw new Error("Usage: node benchmarks/shakespeare_char/train_modal.cjs rehearse|finish|convergence IMAGE_ID RUN_NAME");
}

const root = path.resolve(__dirname, "../..");
const sourceRoot = path.resolve(process.env.SNOWMOON_SHK_SOURCE_ROOT || root);
const volumeName = "snowmoon-shakespeare-checkpoints";
const lifetime = { rehearse: 250, finish: 3350, convergence: 1200 }[mode];

function bundle(archive) {
  const result = spawnSync("tar", ["--no-xattrs", "-czf", archive, "snowmoon.lua", "snowmoon", "examples",
    "third-party/luajit.commit", "build/tiny-shakespeare.txt", "benchmarks/shakespeare_char/compare_convergence.lua"], {
    cwd: sourceRoot, stdio: "inherit", env: { ...process.env, COPYFILE_DISABLE: "1" },
  });
  if (result.error) throw result.error;
  if (result.status !== 0) throw new Error(`Source bundle failed with status ${result.status}`);
}

async function main() {
  const script = readFileSync(path.join(__dirname, "train_modal.sh"), "utf8");
  const requireSDK = createRequire(path.join(root, "build/modal/package.json"));
  const { ModalClient } = requireSDK("modal");
  const modal = new ModalClient();
  let sandbox, stopping, directory, interrupted = false;
  const stop = () => sandbox && (stopping ??= sandbox.terminate({ wait: true }));
  const interrupt = () => { interrupted = true; stop()?.catch(() => {}); };
  process.on("SIGINT", interrupt);
  process.on("SIGTERM", interrupt);

  try {
    let archive;
    if (mode !== "finish") {
      directory = mkdtempSync(path.join(tmpdir(), "snowmoon-training-"));
      archive = path.join(directory, "source.tar.gz");
      bundle(archive);
    }
    const app = await modal.apps.fromName("snowmoon-cuda-check", { createIfMissing: true });
    const image = await modal.images.fromId(imageId);
    const volume = await modal.volumes.fromName(volumeName, { createIfMissing: mode !== "finish", version: 2 });
    if (interrupted) return;
    sandbox = await modal.sandboxes.create(app, image, {
      gpu: "A10G", runtime: "gvisor", blockNetwork: true, timeoutMs: lifetime * 1_000,
      volumes: { "/checkpoints": volume }, command: ["sleep", String(lifetime)],
    });
    console.log(`Modal sandbox: ${sandbox.sandboxId} | volume: ${volumeName}/${runName} | cap: ${lifetime} s`);
    if (archive && !interrupted) await sandbox.filesystem.writeBytes(readFileSync(archive), "/tmp/char-source.tar.gz");
    if (interrupted) return;

    const execution = await sandbox.exec(["timeout", "--kill-after=5s", `${lifetime - 15}s`,
      "bash", "-euo", "pipefail", "-c", script, "shakespeare", mode, runName]);
    const [, , code] = await Promise.all([
      execution.stdout.pipeTo(new WritableStream({ write: (chunk) => process.stdout.write(chunk) })),
      execution.stderr.pipeTo(new WritableStream({ write: (chunk) => process.stderr.write(chunk) })),
      execution.wait(),
    ]);
    if (code !== 0) throw new Error(`Training exited with status ${code}`);
  } finally {
    process.off("SIGINT", interrupt);
    process.off("SIGTERM", interrupt);
    try {
      await stop();
      if (sandbox) console.log(`Stopped sandbox: ${sandbox.sandboxId}`);
    } finally {
      modal.close();
      if (directory) rmSync(directory, { recursive: true, force: true });
    }
  }
}

main().catch(error => { console.error(error.message); process.exitCode = 1; });
