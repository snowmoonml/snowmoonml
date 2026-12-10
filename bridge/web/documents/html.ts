import { micromark } from "micromark";
import type { NotebookDocument } from "./ipynb";
import { displayOutput } from "./output";

export function renderMarkdown(source: string): string {
  return micromark(source, { allowDangerousHtml: false, allowDangerousProtocol: false });
}

function escape(text: string): string {
  return text.replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;").replaceAll('"', "&quot;");
}

export function exportHtml(notebook: NotebookDocument, name: string): string {
  const body = notebook.cells.map((cell) => {
    if (cell.cell_type === "markdown") return `<section>${renderMarkdown(cell.source)}</section>`;
    const outputs = cell.outputs.map((entry) => {
      const output = displayOutput(entry);
      if (!output) return "";
      if (output.kind === "image") {
        const image = `<img alt="${escape(output.alt)}" src="${output.url}">`;
        return output.caption ? `<figure><figcaption>${escape(output.caption)}</figcaption>${image}</figure>` : image;
      }
      if (output.kind === "tensor") {
        const rows = output.rows.map((row) => `<tr>${row.map((value) => `<td>${escape(value)}</td>`).join("")}</tr>`);
        const grid = rows.length ? `<table aria-label="Tensor values"><tbody>${rows.join("")}</tbody></table>` : "";
        const note = output.omitted ? `<small>${output.omitted} values omitted</small>`
          : rows.length === 0 ? "<small>Empty tensor</small>" : "";
        return `<figure class="tensor"><figcaption>${escape(output.label)}</figcaption>${grid}${note}</figure>`;
      }
      if (output.kind === "error") return `<pre class="error">${escape(output.message)}</pre>`;
      return `<pre${output.error ? ' class="error"' : ""}>${escape(output.text)}</pre>`;
    }).join("\n");
    return `<section><pre class="code"><code>${escape(cell.source)}</code></pre>${outputs}</section>`;
  }).join("\n");
  return `<!doctype html>
<html lang="en">
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; img-src data:; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>${escape(name)}</title>
<style>
  :root { color-scheme: light dark; font: 16px/1.55 system-ui, sans-serif; }
  main { width: min(52rem, 100% - 2rem); margin: 3rem auto; overflow-wrap: anywhere; }
  section { margin-block: 1.6rem; }
  pre { white-space: pre-wrap; overflow-wrap: anywhere; }
  .code { padding: .85rem; border: 1px solid GrayText; border-radius: .5rem; }
  .error { color: light-dark(#a92129, #ffaaa3); }
  img { max-width: 100%; }
  .tensor { margin-inline: 0; overflow-x: auto; }
  .tensor table { border-collapse: collapse; margin-block: .3rem; }
  .tensor td { border: 1px solid GrayText; padding: .2rem .6rem; text-align: right; font-family: monospace; }
</style>
<main>
<h1>${escape(name)}</h1>
${body}
</main>
</html>
`;
}
