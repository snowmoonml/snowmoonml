import { flushSync } from "react-dom";
import { createRoot } from "react-dom/client";
import { NotebookCell } from "./notebook-cell";
import type { CellInput } from "./cell-editor";
import type { RunState } from "./run-button";

export function mountCell(host: HTMLElement, index: number, code: string, onRun: () => void, onChange: () => void) {
  const root = createRoot(host);
  let input: CellInput | undefined;
  let output: HTMLDivElement | null = null;
  let disabled = true;
  let status: RunState = "idle";
  const onMount = (editor: CellInput) => { input = editor; };
  const outputRef = (element: HTMLDivElement | null) => { output = element; };
  function render() {
    root.render(<NotebookCell index={index} code={code} status={status} disabled={disabled}
      onRun={onRun} onChange={onChange} onMount={onMount} outputRef={outputRef} />);
  }
  flushSync(render);
  if (!input || !output) throw new Error("The notebook editor did not mount");
  return {
    input,
    output,
    setStatus(value: RunState) {
      if (status === value) return;
      status = value;
      render();
    },
    setDisabled(value: boolean) {
      if (disabled === value) return;
      disabled = value;
      render();
    },
  };
}
