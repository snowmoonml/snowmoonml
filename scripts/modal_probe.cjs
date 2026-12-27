#!/usr/bin/env node
// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0
//
// Run a shell command against a source archive in a private Modal sandbox.
// MODAL_PROFILE=default node scripts/modal_probe.cjs --command '...' [--gpu L4|--cpu]
//   [--timeout 160] [--image IMAGE_ID] [--archive ENGINE_TAR_GZ | --path PATH ...]
//   [--paths-only] [--dry-run]

const { execFileSync } = require("node:child_process");
const { createHash } = require("node:crypto");
const { existsSync, readFileSync, realpathSync } = require("node:fs");
const path = require("node:path");

function option(name, fallback) {
    const index = process.argv.indexOf(name);
    if (index === -1) return fallback;
    if (index + 1 >= process.argv.length) throw Error("missing value for " + name);
    return process.argv[index + 1];
}

const command = option("--command", null);
if (!command) throw Error("usage: scripts/modal_probe.cjs --command '...' [--gpu L4|--cpu] [--timeout 160]"
    + " [--image IMAGE_ID] [--archive ENGINE_TAR_GZ | --path PATH ...] [--paths-only] [--dry-run]");
const timeout = Number(option("--timeout", "160"));
const cpu = process.argv.includes("--cpu");
const gpu = cpu ? undefined : option("--gpu", "L4");
const imageId = option("--image", "im-gulT1e0xhyyZG2UvnCUqVf");
const frozen = option("--archive", null);
if (!Number.isFinite(timeout) || timeout < 1) throw Error("timeout must be positive");
if (cpu && process.argv.includes("--gpu")) throw Error("--cpu and --gpu are mutually exclusive");

const root = realpathSync(path.resolve(__dirname, ".."));
const pathsOnly = process.argv.includes("--paths-only");
const archivePaths = pathsOnly ? []
    : ["Makefile", "snowmoon.lua", "snowmoon", "examples", "tests", "third-party/luajit.commit"];
for (let index = 0; index < process.argv.length; index += 1) {
    if (process.argv[index] !== "--path") continue;
    if (index + 1 >= process.argv.length) throw Error("missing value for --path");
    archivePaths.push(process.argv[index + 1]);
}
if (frozen && (pathsOnly || process.argv.includes("--path"))) {
    throw Error("--archive requires a complete source archive");
}
if (pathsOnly && archivePaths.length === 0) throw Error("--paths-only requires at least one --path");
const archive = frozen ? readFileSync(frozen)
    : execFileSync("tar", ["--no-xattrs", "-czf", "-", "-C", root, "--", ...archivePaths],
        { maxBuffer: 128 * 1024 * 1024 });
const archiveDigest = createHash("sha256").update(archive).digest("hex");

function sourceRevision() {
    const explicit = process.env.SNOWMOON_ENGINE_REVISION;
    if (frozen) {
        const manifest = path.join(path.dirname(path.resolve(frozen)), "candidate.json");
        if (!existsSync(manifest)) return explicit || "unrecorded";
        const { format, engine } = JSON.parse(readFileSync(manifest, "utf8"));
        if (format !== 1 || !engine || engine.archive !== path.basename(frozen)
            || !/^(?:[a-f0-9]{40}|[a-f0-9]{64})$/.test(engine.revision)
            || typeof engine.dirty !== "boolean" || engine.sha256 !== archiveDigest) {
            throw Error("source archive does not match " + manifest);
        }
        const revision = engine.revision + (engine.dirty ? "-dirty" : "");
        if (explicit && explicit !== revision) throw Error("explicit engine revision differs from the archive manifest");
        return revision;
    }
    if (explicit) return explicit;
    try {
        const git = (...args) => execFileSync("git", args, {
            cwd: root, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"],
        }).trim();
        if (git("rev-parse", "--show-toplevel") !== root) return "unrecorded";
        return git("rev-parse", "HEAD") + (git("status", "--porcelain") ? "-dirty" : "");
    } catch {
        return "unrecorded";
    }
}

const engineRevision = sourceRevision().replace(/[^A-Za-z0-9._+-]/g, "_");
if (process.argv.includes("--dry-run")) {
    console.log(JSON.stringify({ command, cpu, gpu, timeout, imageId, engineRevision,
        archivePaths: frozen ? undefined : archivePaths, archiveBytes: archive.length, archiveDigest }));
    process.exit(0);
}
const { ModalClient } = require(path.resolve(__dirname, "../build/modal/node_modules/modal"));
const client = new ModalClient();
let sandbox;
let stopped;
function stop() {
    if (sandbox && !stopped) {
        stopped = sandbox.terminate({ wait: true }).then(() => console.log("Modal sandbox stopped"));
    }
    return stopped;
}
process.on("SIGINT", stop);
process.on("SIGTERM", stop);

async function main() {
    const app = await client.apps.fromName("snowmoon-cuda-check", { createIfMissing: false });
    const image = await client.images.fromId(imageId);
    sandbox = await client.sandboxes.create(app, image, {
        gpu, runtime: "gvisor", blockNetwork: true, timeoutMs: Math.max(180000, (timeout + 30) * 1000),
        command: ["sleep", String(Math.max(180, timeout + 30))],
    });
    console.log(`Started ${sandbox.sandboxId} | source sha256 ${archiveDigest}`);
    try {
        await sandbox.filesystem.writeBytes(archive, "/tmp/engine-tests.tar.gz");
        const script = [
            'work=$(mktemp -d)',
            'tar -xzf /tmp/engine-tests.tar.gz -C "$work"',
            'cd "$work"',
            "export SNOWMOON_ENGINE_REVISION='" + engineRevision + "'",
            'export NVIDIA_TF32_OVERRIDE=0 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1',
            'runner="/opt/snowmoon/build/luajit/$(cat third-party/luajit.commit)/install/bin/luajit"',
            'export LJ="$runner"',
            'uname -srm; "$LJ" -v',
            ...(cpu ? [] : ['nvidia-smi --query-gpu=name,driver_version --format=csv,noheader']),
            command,
        ].join("\n");
        const run = await sandbox.exec(["timeout", "--kill-after=5s", `${timeout}s`, "sh", "-eu", "-c", script]);
        const stream = (input, output) => input.pipeTo(new WritableStream({ write: part => output.write(part) }));
        const [code] = await Promise.all([
            run.wait(), stream(run.stdout, process.stdout), stream(run.stderr, process.stderr),
        ]);
        if (code !== 0) throw Error("Modal checks exited " + code);
    } finally {
        await stop();
    }
}
main().catch(error => { console.error(error); process.exitCode = 1; }).finally(() => client.close());
