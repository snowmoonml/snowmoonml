import { writeFileSync } from "node:fs";
import { build } from "esbuild";

const [destination] = process.argv.slice(2);
if (!destination) throw new Error("Expected a destination for the notebook bundle");
const { outputFiles } = await build({
  entryPoints: ["notebook.js"],
  format: "esm",
  bundle: true,
  minify: true,
  write: false,
  charset: "ascii",
  legalComments: "eof",
  target: "es2022",
  banner: { js: "/* Third-party attribution and license: /third-party-notices.txt */" },
});
const fragments = outputFiles[0].text.match(/[\s\S]{1,8192}/g) ?? [];
const literals = fragments.map((part) => JSON.stringify(part).replaceAll("?", "\\?")).join("\n");
writeFileSync(destination,
  `#pragma once\nnamespace snowmoon::assets {\ninline constexpr char notebook_js[] =\n${literals};\n}\n`);
