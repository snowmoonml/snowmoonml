export type JsonObject = Record<string, unknown>;
type BaseCell = JsonObject & { id: string; source: string; metadata: JsonObject };
export type MarkdownCell = BaseCell & { cell_type: "markdown" };
export type CodeCell = BaseCell & {
  cell_type: "code";
  execution_count: number | null;
  outputs: JsonObject[];
};
export type NotebookCell = MarkdownCell | CodeCell;
export type NotebookDocument = JsonObject & {
  nbformat: 4;
  nbformat_minor: number;
  cells: NotebookCell[];
  metadata: JsonObject;
};

export function isObject(value: unknown): value is JsonObject {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

export function multiline(value: unknown): string | undefined {
  if (typeof value === "string") return value;
  if (Array.isArray(value) && value.every((part) => typeof part === "string")) return value.join("");
}

export function newCell(kind: "lua" | "markdown", source = ""): NotebookCell {
  const base = { id: crypto.randomUUID(), source, metadata: {} };
  return kind === "markdown"
    ? { ...base, cell_type: "markdown" }
    : { ...base, cell_type: "code", execution_count: null, outputs: [] };
}

export function newNotebook(cells: NotebookCell[] = []): NotebookDocument {
  return {
    nbformat: 4,
    nbformat_minor: 5,
    metadata: {
      kernelspec: { name: "xluajit", display_name: "LuaJIT", language: "lua" },
      language_info: { name: "lua", file_extension: ".lua", mimetype: "text/x-lua" },
    },
    cells,
  };
}

export function readNotebook(text: string): NotebookDocument {
  let input: unknown;
  try {
    input = JSON.parse(text.replace(/^\uFEFF/, ""));
  } catch {
    throw new Error("This file is not valid notebook JSON.");
  }
  if (!isObject(input) || input.nbformat !== 4 || !Array.isArray(input.cells) ||
      !isObject(input.metadata) || typeof input.nbformat_minor !== "number" ||
      !Number.isSafeInteger(input.nbformat_minor) || input.nbformat_minor < 0) {
    throw new Error("Open a Jupyter notebook in .ipynb format version 4.");
  }

  const metadata = input.metadata;
  const kernel = isObject(metadata.kernelspec) ? metadata.kernelspec : {};
  const language = isObject(metadata.language_info) ? metadata.language_info.name : undefined;
  const declared = [language, kernel.language].filter((value): value is string => typeof value === "string");
  const supported = (value: string) => /^(lua|luajit|xlua|xluajit|snowmoon)$/i.test(value);
  const foreignKernel = declared.some((value) => !supported(value)) ||
    (!declared.length && typeof kernel.name === "string" && !supported(kernel.name));
  if (foreignKernel && input.cells.some((cell) => isObject(cell) && cell.cell_type === "code")) {
    throw new Error("This notebook uses a different kernel. Snowmoon opens Lua and LuaJIT code cells.");
  }

  const ids = new Set<string>();
  const cells = input.cells.map((cell: unknown, index): NotebookCell => {
    const invalid = () => new Error(`Cell ${index + 1} is not a valid Lua or Markdown cell.`);
    if (!isObject(cell) || !isObject(cell.metadata)) throw invalid();
    const source = multiline(cell.source);
    if (source === undefined) throw invalid();
    const id = typeof cell.id === "string" && /^[a-zA-Z0-9_-]{1,64}$/.test(cell.id) && !ids.has(cell.id)
      ? cell.id : crypto.randomUUID();
    ids.add(id);
    const base = { ...cell, metadata: cell.metadata, id, source };
    if (cell.cell_type === "markdown") return { ...base, cell_type: "markdown" };
    if (cell.cell_type !== "code" || !Array.isArray(cell.outputs) ||
        !cell.outputs.every((output) => isObject(output) && typeof output.output_type === "string") ||
        !(cell.execution_count === null || (typeof cell.execution_count === "number" &&
          Number.isSafeInteger(cell.execution_count) && cell.execution_count >= 0))) throw invalid();
    return { ...base, cell_type: "code", execution_count: cell.execution_count, outputs: cell.outputs };
  });

  const defaults = newNotebook().metadata;
  return {
    ...input,
    nbformat: 4,
    nbformat_minor: Math.max(5, input.nbformat_minor),
    metadata: foreignKernel ? { ...metadata, ...defaults } : { ...defaults, ...metadata },
    cells,
  };
}

export function writeNotebook(notebook: NotebookDocument): string {
  return JSON.stringify(notebook, null, 2) + "\n";
}
