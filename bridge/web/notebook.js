import { mountCell } from "./cells/mount-cell";
import { NotebookSession } from "./session";
import { createSliders } from "./slider.js";

const get = (id) => document.getElementById(id);
const cells = [];
let activeCell;
let working = false;
const session = new NotebookSession((ready) => {
  setStatus(ready ? "Ready · LuaJIT starts with the first cell" : "Disconnected. Reload for a new session.");
  refreshControls();
});

const sliders = createSliders((id, value, output) => work(async () => {
  const ok = await session.request({ type: "slider", id, value }, receive());
  if (!ok) throw new Error("The kernel did not accept the slider update");
  markStale(cells.findIndex((cell) => cell.output === output) + 1);
  return "Slider updated";
}));

function refreshControls() {
  const disabled = working || !session.ready;
  document.querySelectorAll("[data-run-control]").forEach((button) => {
    button.disabled = disabled;
  });
  get("add").disabled = working;
  for (const cell of cells) {
    cell.view.setDisabled(disabled);
    cell.view.input.setReadOnly(working);
  }
  get("connection").dataset.connected = String(session.ready);
}

function print(output, value, error = false) {
  const text = document.createElement("pre");
  text.textContent = value;
  if (error) text.className = "error";
  output.append(text);
}

function display(output, bundle) {
  for (const type of ["image/png", "image/jpeg"]) {
    if (typeof bundle[type] === "string") {
      const image = document.createElement("img");
      image.src = `data:${type};base64,${bundle[type]}`;
      image.alt = "Lua cell output";
      output.append(image);
      return;
    }
  }
  if ("application/json" in bundle)
    print(output, JSON.stringify(bundle["application/json"], null, 2));
}

function receive(output) {
  return ({ type, content }) => {
    if (type === "comm_msg") sliders.update(content);
    if (!output) return;
    if (type === "stream") print(output, content.text, content.name === "stderr");
    if (type === "error") print(output, content.evalue, true);
    if (type === "display_data") display(output, content.data);
    if (type === "comm_open") {
      sliders.render(content, output);
      refreshControls();
    }
  };
}

function setStatus(message) { get("status").textContent = message; }

async function work(action) {
  if (working || !session.ready) return;
  working = true;
  refreshControls();
  setStatus("Running…");
  try {
    setStatus(await action());
  } catch (error) {
    setStatus(error.message);
  } finally {
    working = false;
    refreshControls();
  }
}

async function run(cell) {
  const { output, view } = cell;
  const index = cells.indexOf(cell);
  markStale(index + 1);
  setCellState(cell, "running");
  output.replaceChildren();
  try {
    const success = await session.request({ type: "execute", code: view.input.value }, receive(output));
    setCellState(cell, success ? "ran" : "error");
    return success;
  } catch (error) {
    setCellState(cell, "error");
    throw error;
  }
}

async function reset() {
  await session.request({ type: "reset" });
  sliders.clear();
  for (const cell of cells) {
    cell.output.replaceChildren();
    setCellState(cell, "idle");
  }
}

function setCellState(cell, state) {
  cell.status = state;
  cell.outline.dataset.state = state;
  cell.view.setStatus(state);
}

function markStale(index) {
  for (const cell of cells.slice(index)) {
    if (cell.status === "ran" || cell.status === "error") setCellState(cell, "stale");
  }
}

function selectCell(cell) {
  if (activeCell === cell) return;
  activeCell?.outline.removeAttribute("aria-current");
  activeCell?.section.removeAttribute("data-active");
  cell.outline.setAttribute("aria-current", "location");
  cell.section.dataset.active = "";
  activeCell = cell;
}

function addCell(code = "") {
  const index = cells.length + 1;
  const section = document.createElement("section");
  section.id = `cell-${index}`;
  section.setAttribute("aria-label", `Cell ${index}`);
  get("cells").append(section);
  const row = document.createElement("li");
  const outline = document.createElement("a");
  outline.href = `#${section.id}`;
  outline.textContent = `Cell ${index}`;
  row.append(outline);
  get("outline").append(row);
  const view = mountCell(section, index, code,
    () => work(async () => await run(cell) ? "Cell completed" : "Cell failed"),
    () => markStale(cells.indexOf(cell)),
  );
  const cell = { view, output: view.output, status: "idle", outline, section };
  outline.addEventListener("click", (event) => {
    if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
    event.preventDefault();
    selectCell(cell);
    section.scrollIntoView({ block: "nearest" });
    view.input.focus();
  });
  section.addEventListener("focusin", () => selectCell(cell));
  cells.push(cell);
  if (!activeCell) selectCell(cell);
  refreshControls();
  return view.input;
}

get("add").addEventListener("click", () => addCell().focus());
get("reset").addEventListener("click", () => work(async () => {
  await reset();
  return "Kernel reset";
}));
get("run-all").addEventListener("click", () => work(async () => {
  await reset();
  for (const cell of cells) {
    if (!await run(cell)) return "Stopped on cell error";
  }
  return "All cells completed";
}));

addCell('value = 42\ngain = snowmoon.slider("Gain", 0, 10, 1, 3)\nprint(jit.version)');
addCell('assert(value == 42, "Run the first cell")\nprint("Value from cell 1:", value)\nprint("Gain:", gain:get())');
