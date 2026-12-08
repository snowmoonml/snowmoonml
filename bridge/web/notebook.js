const get = (id) => document.getElementById(id);
const cells = [];
const socket = new WebSocket(`ws://${location.host}/session`);
let pending;
let working = false;

function refreshControls() {
  const disconnected = socket.readyState !== WebSocket.OPEN;
  document.querySelectorAll("button").forEach((button) => {
    button.disabled = working || (disconnected && button.id !== "add");
  });
  document.querySelectorAll("textarea").forEach((editor) => {
    editor.readOnly = working;
  });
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

function request(message, output) {
  return new Promise((resolve, reject) => {
    socket.send(JSON.stringify(message));
    pending = { resolve, reject, output };
  });
}

socket.addEventListener("open", () => {
  get("status").textContent = "Ready · LuaJIT starts with the first cell";
  refreshControls();
});

socket.addEventListener("close", () => {
  pending?.reject(new Error("Disconnected. Reload to start a new session."));
  pending = undefined;
  get("status").textContent = "Disconnected. Reload to start a new session.";
  refreshControls();
});

socket.addEventListener("message", ({ data }) => {
  if (!pending) return;
  const { type, status, content, message } = JSON.parse(data);
  const { output } = pending;
  if (type === "stream") print(output, content.text, content.name === "stderr");
  if (type === "error") print(output, content.evalue, true);
  if (type === "display_data") display(output, content.data);
  if (type === "done" || type === "reset" || type === "bridge_error") {
    const { resolve, reject } = pending;
    pending = undefined;
    if (type === "bridge_error") reject(new Error(message));
    else resolve(status !== "error");
  }
});

async function work(action) {
  if (working || socket.readyState !== WebSocket.OPEN) return;
  working = true;
  refreshControls();
  get("status").textContent = "Running…";
  try {
    get("status").textContent = await action();
  } catch (error) {
    get("status").textContent = error.message;
  } finally {
    working = false;
    refreshControls();
  }
}

async function run({ editor, output }) {
  output.replaceChildren();
  return request({ type: "execute", code: editor.value }, output);
}

async function reset() {
  await request({ type: "reset" });
  for (const { output } of cells) output.replaceChildren();
}

function addCell(code = "") {
  const section = document.createElement("section");
  const bar = document.createElement("div");
  bar.className = "cell-bar";
  const label = document.createElement("span");
  label.textContent = `Cell ${cells.length + 1}`;
  const button = document.createElement("button");
  button.type = "button";
  button.textContent = "Run cell";
  const editor = document.createElement("textarea");
  editor.rows = 3;
  editor.value = code;
  editor.spellcheck = false;
  editor.setAttribute("aria-label", `Lua cell ${cells.length + 1}`);
  const output = document.createElement("div");
  output.className = "output";
  output.setAttribute("aria-live", "polite");
  const cell = { editor, output };
  const execute = () => work(async () => await run(cell) ? "Cell completed" : "Cell failed");
  button.addEventListener("click", execute);
  editor.addEventListener("keydown", (event) => {
    if (event.shiftKey && event.key === "Enter") {
      event.preventDefault();
      execute();
    }
  });
  bar.append(label, button);
  section.append(bar, editor, output);
  get("cells").append(section);
  cells.push(cell);
  refreshControls();
  return editor;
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

addCell('value = 42\nprint(jit.version)');
addCell('assert(value == 42, "Run the first cell")\nprint("Value from cell 1:", value)');
