// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

// Runs the pretrained TinyStories-1M GPT-Neo parity workload on a Modal L4.
// Prepare build/pretrained/tinystories-1m with prepare_tinystories.py first.
const path = require("node:path");
const { execFileSync } = require("node:child_process");
const { ModalClient } = require(path.resolve(__dirname, "../../build/modal/node_modules/modal"));
const client = new ModalClient();
const modelDir = path.resolve(__dirname, "../../build/pretrained/tinystories-1m");
const paths = [
    "snowmoon.lua", "snowmoon", "examples/tinystories", "benchmarks/clock.lua",
    "benchmarks/stage4/pretrained.lua", "benchmarks/stage4/tinystories_reference.json",
    "third-party/luajit.commit",
    "build/pretrained/tinystories-1m/config.json", "build/pretrained/tinystories-1m/vocab.json",
    "build/pretrained/tinystories-1m/merges.txt", "build/pretrained/tinystories-1m/tokenizer.json",
    "build/pretrained/tinystories-1m/tokenizer_config.json",
    "build/pretrained/tinystories-1m/special_tokens_map.json",
    "build/pretrained/tinystories-1m/engine.safetensors",
];
const archive = execFileSync("tar", ["--no-xattrs", "-czf", "-", ...paths], { maxBuffer: 64 * 1024 * 1024 });
let sandbox, stopped;
function stop() {
    if (sandbox && !stopped) stopped = sandbox.terminate({ wait: true }).then(() => console.log("GPU sandbox stopped"));
    return stopped;
}
process.on("SIGINT", stop);
process.on("SIGTERM", stop);
async function main() {
    const app = await client.apps.fromName("snowmoon-cuda-check", { createIfMissing: false });
    const image = await client.images.fromId("im-gulT1e0xhyyZG2UvnCUqVf");
    sandbox = await client.sandboxes.create(app, image, {
        gpu: "L4", runtime: "gvisor", blockNetwork: true, timeoutMs: 240000, command: ["sleep", "240"],
    });
    console.log("Started " + sandbox.sandboxId);
    try {
        await sandbox.filesystem.writeBytes(archive, "/tmp/pretrained-tests.tar.gz");
        const command = [
            'work=$(mktemp -d)',
            'tar -xzf /tmp/pretrained-tests.tar.gz -C "$work"',
            'cd "$work"',
            'runner="/opt/snowmoon/build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"',
            'export NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1',
            'nvidia-smi --query-gpu=name,driver_version --format=csv,noheader',
            '"$runner" benchmarks/stage4/pretrained.lua cuda build/pretrained/tinystories-1m benchmarks/stage4/tinystories_reference.json',
        ].join("\n");
        const run = await sandbox.exec(["timeout", "--kill-after=5s", "200s", "sh", "-eu", "-c", command]);
        const stream = (input, output) => input.pipeTo(new WritableStream({ write: part => output.write(part) }));
        const [code] = await Promise.all([run.wait(), stream(run.stdout, process.stdout), stream(run.stderr, process.stderr)]);
        if (code !== 0) throw Error("CUDA pretrained checks exited " + code);
    } finally {
        await stop();
    }
}
main().catch(error => { console.error(error); process.exitCode = 1; }).finally(() => client.close());
