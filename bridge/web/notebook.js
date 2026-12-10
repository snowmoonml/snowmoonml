import { readSlider } from "./cells/cell-output";
import { mountCell } from "./cells/mount-cell";
import { notebookFiles } from "./documents/files";
import { isObject, newCell, newNotebook } from "./documents/ipynb";
import { captureOutput } from "./documents/output";
import { ExecutionStopped, NotebookSession } from "./session";
import { mountNotebookShell } from "./notebook-shell";

const get = (id) => document.getElementById(id);
const cells = [];
let nextCellId = 1;
let activeCell;
let working = false;
let executing = false;
let stopping = false;
let documentModel;
const shell = mountNotebookShell(get("app"), {
  create: () => files.create(),
  rename: (title) => files.rename(title),
  open: (chooseFile) => files.open(chooseFile),
  openFile: (file) => files.openFile(file),
  save: (asCopy) => files.save(asCopy),
  exportNotebook: () => files.exportNotebook(),
  exportHtml: () => files.exportHtml(),
  run: (restart) => work(async () => {
    if (restart) {
      await reset();
      files.changed();
    }
    return runAll();
  }, true),
  reset: () => work(async () => {
    await reset();
    files.changed();
    return "Kernel reset";
  }),
  stop() {
    if (!session.stop()) return;
    stopping = true;
    refreshControls();
    setStatus("Stopping…");
  },
  appendCell: (kind) => insertCell(cells.length, kind),
  focusCell(id) {
    const cell = cells.find((item) => item.section.id === id);
    if (cell) focusCell(cell);
  },
});
const session = new NotebookSession((ready) => {
  setStatus(ready ? "Ready · LuaJIT starts with the first cell" : "Disconnected. Reload for a new session.");
  refreshControls();
});

const sliders = new Map();

async function commitSlider(id, value) {
  const widget = sliders.get(id);
  if (!widget) return;
  await work(async () => {
    const result = await session.request({ type: "slider", id, value }, receive());
    if (!result.succeeded) throw new Error("The kernel did not accept the slider update");
    markStale(cells.indexOf(widget.cell) + 1);
    return "Slider updated";
  });
}

function clearOutput(cell) {
  for (const item of cell.output) {
    if ("slider" in item) sliders.delete(item.slider.id);
  }
  cell.output = [];
  cell.view.setOutput(cell.output);
}

function refreshControls() {
  const disabled = working || !session.ready;
  document.querySelectorAll("[data-run-control]").forEach((button) => {
    button.disabled = disabled;
  });
  document.querySelectorAll("[data-edit-control]").forEach((button) => {
    button.disabled = working;
  });
  for (const cell of cells) {
    cell.view.setDisabled(disabled);
    cell.view.input.setReadOnly(working);
  }
  shell.update({ ready: session.ready, working, executing, stopping });
}

function receive(cell) {
  return (event) => {
    const { type, content } = event;
    if (type === "comm_msg") {
      const widget = sliders.get(content.comm_id);
      if (widget && isObject(content.data) && Number.isFinite(content.data.value)) {
        widget.item.slider.value = content.data.value;
        widget.cell.view.setOutput(widget.cell.output);
      }
    }
    if (!cell) return;
    const entry = captureOutput(event);
    if (entry) {
      cell.model.outputs.push(entry);
      cell.output.push({ entry });
      cell.view.setOutput(cell.output);
    }
    if (type === "comm_open") {
      const slider = readSlider(content);
      if (!slider) return;
      const previous = sliders.get(slider.id);
      if (previous) {
        previous.cell.output = previous.cell.output.filter((item) => item !== previous.item);
        previous.cell.view.setOutput(previous.cell.output);
      }
      const item = { slider };
      sliders.set(slider.id, { cell, item });
      cell.output.push(item);
      cell.view.setOutput(cell.output);
    }
  };
}

function setStatus(message) { shell.update({ message }); }

async function work(action, cancellable = false) {
  if (working || !session.ready) return;
  working = true;
  executing = cancellable;
  stopping = false;
  refreshControls();
  setStatus("Running…");
  try {
    setStatus(await action());
  } catch (error) {
    if (error instanceof ExecutionStopped) {
      for (const { cell, item } of sliders.values()) {
        item.slider.active = false;
        cell.view.setOutput(cell.output);
      }
      sliders.clear();
      markStale(0);
    }
    setStatus(error.message);
  } finally {
    working = false;
    executing = false;
    refreshControls();
    shell.refreshWorkspace();
  }
}

async function run(cell) {
  const { view, model } = cell;
  const index = cells.indexOf(cell);
  markStale(index + 1);
  setCellState(cell, "running");
  clearOutput(cell);
  model.outputs = [];
  model.execution_count = null;
  try {
    const result = await session.request({ type: "execute", code: view.input.value }, receive(cell));
    model.execution_count = result.executionCount;
    setCellState(cell, result.succeeded ? "ran" : "error", result.elapsedMs);
    return result.succeeded;
  } catch (error) {
    setCellState(cell, error instanceof ExecutionStopped ? "stale" : "error");
    throw error;
  } finally {
    files.changed();
  }
}

async function reset() {
  await session.request({ type: "reset" });
  for (const cell of cells) {
    clearOutput(cell);
    if (cell.kind === "lua") {
      cell.model.outputs = [];
      cell.model.execution_count = null;
    }
    setCellState(cell, "idle");
  }
}

function setCellState(cell, state, elapsedMs) {
  cell.status = state;
  cell.view.setStatus(state, elapsedMs);
  updateCellLinks();
}

function markStale(index) {
  for (const cell of cells.slice(index)) {
    if (cell.status === "ran" || cell.status === "error") setCellState(cell, "stale");
  }
}

function selectCell(cell) {
  if (activeCell === cell) return;
  const previous = activeCell;
  activeCell = cell;
  previous?.section.removeAttribute("data-active");
  previous?.view.setSelected(false);
  cell.section.dataset.active = "";
  cell.view.setSelected(true);
  updateCellLinks();
}

function focusCell(cell) {
  selectCell(cell);
  cell.section.scrollIntoView({ block: "nearest" });
  cell.view.input.focus();
}

function insertCell(position, kind) {
  if (working) return;
  focusCell(addCell("", position, kind));
  files.changed();
}

function renumberCells(start) {
  for (let offset = start; offset < cells.length; offset++) {
    const item = cells[offset];
    const number = offset + 1;
    item.section.setAttribute("aria-label", `Cell ${number}`);
    item.view.setIndex(number);
  }
  updateCellLinks();
}

function cellTitle(kind, source) {
  const line = source.split(/\r?\n/).find((line) => line.trim() && (kind !== "lua" || !line.trimStart().startsWith("--")));
  const title = line?.trim() ?? "";
  return (kind === "markdown" ? title.replace(/^#{1,6}\s+/, "").replace(/\s+#+$/, "") : title).slice(0, 120);
}

function updateCellLinks() {
  shell.update({ cellLinks: cells.map((cell) => ({
    id: cell.section.id, title: cell.title, kind: cell.kind, status: cell.status, current: cell === activeCell,
  })) });
}

function deleteCell(cell) {
  const index = cells.indexOf(cell);
  if (working || index < 0) return;
  if ((cell.view.input.value.trim() || cell.output.length) &&
      !window.confirm(`Delete cell ${index + 1} and its contents?`)) return;
  if (activeCell === cell) activeCell = undefined;
  cells.splice(index, 1);
  removeCellView(cell);
  renumberCells(index);
  if (cell.kind === "lua") markStale(index);
  const neighbor = cells[index] ?? cells[index - 1];
  if (neighbor) focusCell(neighbor);
  else {
    activeCell = undefined;
    get("end-gap").firstElementChild.focus();
  }
  setStatus(cell.kind === "lua"
    ? "Cell deleted. Use Notebook options → Restart and run all to rebuild LuaJIT state."
    : "Markdown cell deleted.");
  files.changed();
}

function removeCellView(cell) {
  clearOutput(cell);
  cell.view.destroy();
  cell.section.remove();
  cell.gap.remove();
}

function moveCell(cell, direction) {
  const index = cells.indexOf(cell);
  const target = index + direction;
  const neighbor = cells[target];
  if (working || !neighbor) return;
  [cells[index], cells[target]] = [neighbor, cell];
  const [first, second] = direction < 0 ? [cell, neighbor] : [neighbor, cell];
  second.gap.before(first.gap, first.section);
  renumberCells(Math.min(index, target));
  if (cell.kind === "lua" && neighbor.kind === "lua") markStale(Math.min(index, target));
  focusCell(cell);
  files.changed();
}

function duplicateCell(cell) {
  if (working) return;
  const code = cell.view.input.value;
  const model = { ...cell.model, ...newCell(cell.kind, code), metadata: cell.model.metadata };
  focusCell(addCell(code, cells.indexOf(cell) + 1, cell.kind, model));
  files.changed();
}

function addCell(code = "", position = cells.length, kind = "lua", model = newCell(kind, code)) {
  const next = cells[position];
  const section = document.createElement("section");
  section.id = `cell-${nextCellId++}`;
  const gap = document.createElement("div");
  gap.className = "cell-gap";
  get("cells").insertBefore(gap, next?.gap ?? get("end-gap"));
  gap.after(section);
  const view = mountCell(section, gap, {
    kind,
    index: position + 1,
    code,
    onRun: () => work(async () => await run(cell) ? "Cell completed" : "Cell failed", true),
    onDelete: () => deleteCell(cell),
    onMove: (direction) => moveCell(cell, direction),
    onDuplicate: () => duplicateCell(cell),
    onInsert: (kind) => insertCell(cells.indexOf(cell), kind),
    onSlider: commitSlider,
    onChange: () => {
      if (kind === "lua") {
        if (cell.status === "idle") setCellState(cell, "edited");
        markStale(cells.indexOf(cell));
      }
      const title = cellTitle(kind, cell.view.input.value);
      if (title !== cell.title) {
        cell.title = title;
        updateCellLinks();
      }
      files.changed();
    },
  });
  const output = model.cell_type === "code" ? model.outputs.map((entry) => ({ entry })) : [];
  const cell = { kind, model, view, output, status: "idle", section, gap, title: cellTitle(kind, code) };
  if (output.length) view.setOutput(output);
  section.addEventListener("focusin", (event) => {
    if (!event.target.closest(".markdown-preview a")) selectCell(cell);
  });
  section.addEventListener("click", (event) => {
    if (event.target.closest(".markdown-preview a")) return;
    if (kind === "markdown" && activeCell !== cell) focusCell(cell);
    else selectCell(cell);
  }, { capture: true });
  cells.splice(position, 0, cell);
  if (model.cell_type === "code" && (model.execution_count !== null || output.length)) setCellState(cell, "stale");
  renumberCells(position);
  if (kind === "lua") markStale(position + 1);
  refreshControls();
  return cell;
}

function loadNotebook(notebook) {
  for (const cell of cells) removeCellView(cell);
  cells.length = 0;
  activeCell = undefined;
  documentModel = notebook;
  for (const model of notebook.cells) {
    addCell(model.source, cells.length, model.cell_type === "code" ? "lua" : "markdown", model);
  }
  if (cells[0]?.kind === "lua") selectCell(cells[0]);
  updateCellLinks();
}

const files = notebookFiles({
  snapshot: () => ({
    ...documentModel,
    cells: cells.map((cell) => ({ ...cell.model, source: cell.view.input.value })),
  }),
  async replace(notebook) {
    working = true;
    refreshControls();
    try {
      if (session.ready) await session.request({ type: "reset" });
      loadNotebook(notebook);
      setStatus(session.ready ? "Ready · LuaJIT starts with the first cell" : "Disconnected");
    } finally {
      working = false;
      refreshControls();
    }
  },
  canReplace: () => !working,
  create: () => newNotebook([newCell("lua")]),
  onState(file) {
    document.title = `${file.name} · Snowmoon`;
    shell.update({ file });
  },
});
async function runAll() {
  for (const cell of cells) {
    if (cell.kind === "lua" && !await run(cell)) return "Stopped on cell error";
  }
  return "All cells completed";
}
loadNotebook(files.restored ?? newNotebook([
  newCell("lua", 'value = 42\ngain = snowmoon.slider("Gain", 0, 10, 1, 3)\nprint(jit.version)'),
  newCell("lua", 'print("Value from cell 1:", value)\nprint("Gain:", gain:get())'),
  newCell("lua", [
    "local loss = {1.20, 0.92, 0.71, 0.55, 0.44, 0.36, 0.30, 0.26, 0.23, 0.21}",
    'snowmoon.plot(loss, "Training loss by epoch")',
  ].join("\n")),
]));
