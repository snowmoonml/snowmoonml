// SPDX-FileCopyrightText: Copyright (c) 2026 Snowmoon contributors
// SPDX-License-Identifier: Apache-2.0

const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const { once } = require("node:events");
const fs = require("node:fs/promises");
const net = require("node:net");
const os = require("node:os");
const path = require("node:path");
const { setTimeout: delay } = require("node:timers/promises");

async function main(args) {
    assert.equal(args.length, 6,
        "Usage: node tests/release/notebook_smoke.cjs BRIDGE ROCK_TREE DKJSON PLAYWRIGHT_CORE CHROME BUILD_ID");
    const [bridge, tree, dkjson, playwright, chrome] = args.slice(0, 5).map((value) => path.resolve(value));
    const build = args[5];
    const { chromium } = require(playwright);
    const installed = path.join(tree, "share", "lua", "5.1");
    const workspace = await fs.mkdtemp(path.join(os.tmpdir(), "snowmoon-notebook-release-"));
    let browser, server, stopped, error;
    let diagnostics = "";
    try {
        await fs.copyFile(dkjson, path.join(workspace, "dkjson.lua"));
        const source = [
            "local sm = require('snowmoon')",
            "local grad = sm.grad(function(x) return (x * x):sum() end)(sm.tensor({1, 2, 3}))",
            "print('candidate', require('snowmoon.build_identity').id)",
            "print('gradient', grad:get(1), grad:get(2), grad:get(3))",
        ].join("\n");
        const notebook = {
            nbformat: 4, nbformat_minor: 5,
            metadata: { kernelspec: { name: "snowmoon-lua", display_name: "Snowmoon LuaJIT", language: "lua" } },
            cells: [{ id: "installed-gradient", cell_type: "code", metadata: {}, execution_count: null,
                source, outputs: [] }],
        };
        await fs.writeFile(path.join(workspace, "candidate.ipynb"), JSON.stringify(notebook));

        const reservation = net.createServer().listen(0, "127.0.0.1");
        await once(reservation, "listening");
        const { port } = reservation.address();
        await new Promise((resolve) => reservation.close(resolve));
        const origin = `http://127.0.0.1:${port}`;
        server = spawn(bridge, ["--port", String(port), "--workspace", workspace], {
            cwd: workspace,
            env: { ...process.env, LUA_PATH: `${installed}/?.lua;${workspace}/?.lua`,
                LUA_CPATH: path.join(tree, "lib", "lua", "5.1", "?.so"), OPENBLAS_NUM_THREADS: "1" },
            stdio: ["ignore", "ignore", "pipe"],
        });
        stopped = new Promise((resolve) => server.once("close", resolve));
        server.on("error", (failure) => { error = failure; });
        server.stderr.on("data", (chunk) => { diagnostics += chunk; });
        for (let attempt = 0; ; ++attempt) {
            if (error) throw error;
            assert(attempt < 50 && server.exitCode === null, "Notebook bridge did not start");
            if (await fetch(origin).then((response) => response.ok, () => false)) break;
            await delay(100);
        }

        browser = await chromium.launch({ executablePath: chrome, headless: true });
        const page = await browser.newPage();
        page.setDefaultTimeout(15_000);
        await page.goto(origin);
        await page.getByRole("tab", { name: "Project files" }).click();
        await page.getByRole("button", { name: "Open notebook candidate.ipynb", exact: true }).click();
        await page.getByText("Opened from project", { exact: true }).waitFor();
        await page.getByRole("button", { name: "Run all", exact: true }).click();
        await page.waitForFunction(() => /All cells completed|Stopped on cell error|Disconnected/.test(
            document.querySelector("#status")?.textContent), null, { timeout: 15_000 });
        const output = (await page.locator(".output").allTextContents()).join("\n");
        assert.equal(await page.locator("#status").innerText(), "All cells completed", output);
        assert(output.includes(`candidate\t${build}`) && /gradient\s+2\s+4\s+6\b/.test(output), output);
        console.log(`PASS Notebook browser executed installed build ${build} and returned gradient [2, 4, 6]`);
    } catch (failure) {
        if (diagnostics) process.stderr.write(diagnostics);
        throw failure;
    } finally {
        try {
            if (browser) await browser.close();
        } finally {
            if (server) {
                server.kill();
                await stopped;
            }
            await fs.rm(workspace, { recursive: true, force: true });
        }
    }
}

main(process.argv.slice(2)).catch((error) => { console.error(error); process.exitCode = 1; });
