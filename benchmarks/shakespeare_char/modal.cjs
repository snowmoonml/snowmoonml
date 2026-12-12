const { spawnSync } = require("node:child_process");
const { readFileSync, mkdtempSync, rmSync } = require("node:fs");
const { createRequire } = require("node:module");
const { tmpdir } = require("node:os");
const path = require("node:path");

const root = path.resolve(__dirname, "../..");
const [mode, imageId, extra] = process.argv.slice(2);
const gpu = process.env.SNOWMOON_MODAL_GPU || "A10G";
if (!["prepare", "baseline", "matched", "compare", "verify", "pilot"].includes(mode) || !/^im-[a-zA-Z0-9]+$/.test(imageId)
    || !["A10G", "T4", "L4"].includes(gpu) || (mode === "compare" && !extra)
    || (mode === "pilot" && !["4", "8", "16"].includes(extra))) {
  throw new Error("Usage: node benchmarks/shakespeare_char/modal.cjs MODE IMAGE_ID [BASELINE_ARCHIVE for compare or MICROBATCH for pilot]");
}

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
      const source = readFileSync(path.join(__dirname, "libtorch.cpp")).toString("base64");
      const built = await image.dockerfileCommands([
        "RUN apt-get update && apt-get install -y --no-install-recommends cuda-cudart-dev-12-6 cuda-crt-12-6 && rm -rf /var/lib/apt/lists/*",
        `RUN printf '%s' '${source}' | base64 -d > /tmp/shakespeare-char.cpp`,
        "RUN g++ -std=c++17 -O2 -I/usr/local/cuda/include -I/opt/libtorch/include -I/opt/libtorch/include/torch/csrc/api/include /tmp/shakespeare-char.cpp -L/opt/libtorch/lib -Wl,-rpath,/opt/libtorch/lib -Wl,--allow-shlib-undefined -Wl,--no-as-needed -ltorch -ltorch_cpu -ltorch_cuda -lc10 -lc10_cuda -o /opt/shakespeare-char",
      ]).build(app);
      console.log(`Benchmark image ready: ${built.imageId}`);
      return;
    }
    directory = mkdtempSync(path.join(tmpdir(), "snowmoon-char-"));
    const archive = path.join(directory, "candidate.tar.gz");
    const output = path.join(root, "build/release-checks");
    shell("mkdir", ["-p", output]);
    shell("tar", ["--no-xattrs", "-czf", archive, "Makefile", "snowmoon.lua", "snowmoon", "tests", "examples",
      "third-party/luajit.commit", "benchmarks/shakespeare_char", "build/tiny-shakespeare.txt"]);
    if (interrupted) return;
    sandbox = await modal.sandboxes.create(app, image, {
      gpu, runtime: "gvisor", blockNetwork: true, timeoutMs: 170_000, command: ["sleep", "170"],
    });
    console.log(`Modal sandbox: ${sandbox.sandboxId}`);
    if (interrupted) return;
    await sandbox.filesystem.copyFromLocal(archive, "/tmp/char-candidate.tar.gz");
    if (mode === "compare") await sandbox.filesystem.copyFromLocal(path.resolve(extra), "/tmp/char-baseline.tar.gz");
    if (interrupted) return;

    const execution = await sandbox.exec(["timeout", "--kill-after=5s", "145s", "sh", "-eu", "-c", `
      export NVIDIA_TF32_OVERRIDE=0 OMP_NUM_THREADS=1
      work=$(mktemp -d)
      cd "$work"
      tar -xzf /tmp/char-candidate.tar.gz
      pinned="/opt/snowmoon/build/luajit/$(cat third-party/luajit.commit)"
      runner="$pinned/install/bin/luajit"
      run() { "$runner" examples/tiny_gpt/shakespeare_char.lua build/tiny-shakespeare.txt "$1" cuda "$2" 2; }
      if [ "$1" = verify ]; then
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
      if [ "$1" = baseline ] || [ "$1" = compare ]; then
        tar -czf /tmp/char-profile.tar.gz profile.nsys-rep profile.sqlite
      fi
    `, "sh", mode, extra ?? ""]);
    const [, , code] = await Promise.all([
      execution.stdout.pipeTo(new WritableStream({ write: (chunk) => process.stdout.write(chunk) })),
      execution.stderr.pipeTo(new WritableStream({ write: (chunk) => process.stderr.write(chunk) })),
      execution.wait(),
    ]);
    if (code !== 0) throw new Error(`Benchmark exited with status ${code}`);
    if (mode === "baseline" || mode === "compare") {
      const profile = path.join(output, `shakespeare-char-${mode}-profile.tar.gz`);
      await sandbox.filesystem.copyToLocal("/tmp/char-profile.tar.gz", profile);
      console.log(`Saved profile: ${profile}`);
      if (mode === "baseline") shell("cp", [archive, path.join(output, "shakespeare-char-baseline-source.tar.gz")]);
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
