// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

// Runs the Stage 4 Llama-style workload on a Modal NVIDIA L4 sandbox.
const path = require("node:path");
const { execFileSync } = require("node:child_process");
const { ModalClient } = require(path.resolve(__dirname, "../../build/modal/node_modules/modal"));
const precision = process.argv[2] || "float32";
if (!["float32", "bfloat16", "bfloat16_activations"].includes(precision)) {
    throw new Error("precision must be float32, bfloat16, or bfloat16_activations");
}
const client = new ModalClient();
const paths = [
    "snowmoon.lua", "snowmoon", "benchmarks/clock.lua", "benchmarks/stage4/llama.lua",
    "examples/llama/llama_model.lua", "third-party/luajit.commit",
];
const archive = execFileSync("tar", ["--no-xattrs", "-czf", "-", ...paths], { maxBuffer: 32 * 1024 * 1024 });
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
        await sandbox.filesystem.writeBytes(archive, "/tmp/llama-tests.tar.gz");
        const command = [
            'work=$(mktemp -d)',
            'tar -xzf /tmp/llama-tests.tar.gz -C "$work"',
            'cd "$work"',
            'runner="/opt/snowmoon/build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"',
            'export NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LUA_PATH="./?.lua;./?/init.lua;;"',
            'nvidia-smi --query-gpu=name,driver_version --format=csv,noheader',
            '"$runner" benchmarks/stage4/llama.lua cuda ' + precision + '',
        ].join("\n");
        const run = await sandbox.exec(["timeout", "--kill-after=5s", "200s", "sh", "-eu", "-c", command]);
        const stream = (input, output) => input.pipeTo(new WritableStream({ write: part => output.write(part) }));
        const [code] = await Promise.all([run.wait(), stream(run.stdout, process.stdout), stream(run.stderr, process.stderr)]);
        if (code !== 0) throw Error("Stage 4 Llama CUDA checks exited " + code);
    } finally {
        await stop();
    }
}
main().catch(error => { console.error(error); process.exitCode = 1; }).finally(() => client.close());
