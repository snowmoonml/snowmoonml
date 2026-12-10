import { createPortal, flushSync } from "react-dom";
import { createRoot } from "react-dom/client";
import { InsertControls } from "./insert-controls";
import { NotebookCell, type CellKind } from "./notebook-cell";
import type { CellInput } from "./cell-editor";
import type { OutputItem } from "./cell-output";
import type { RunState } from "./run-button";

interface Options {
  kind: CellKind;
  index: number;
  code: string;
  onRun(): void;
  onDelete(): void;
  onChange(): void;
  onMove(direction: -1 | 1): void;
  onDuplicate(): void;
  onInsert(kind: CellKind): void;
  onSlider(id: string, value: number): Promise<void>;
}

export function mountCell(host: HTMLElement, gap: HTMLElement, {
  kind, index, code, onRun, onDelete, onChange, onMove, onDuplicate, onInsert, onSlider,
}: Options) {
  const root = createRoot(host);
  let input: CellInput | undefined;
  let output: readonly OutputItem[] = [];
  let disabled = true;
  let selected = false;
  let status: RunState = "idle";
  let elapsedMs: number | undefined;
  const onMount = (editor: CellInput) => { input = editor; };
  function render() {
    root.render(
      <>
        {createPortal(<InsertControls index={index} onInsert={onInsert} />, gap)}
        <NotebookCell kind={kind} index={index} code={code} status={status} elapsedMs={elapsedMs}
          disabled={disabled} selected={selected}
          onRun={onRun} onDelete={onDelete} onChange={onChange}
          onMove={onMove} onDuplicate={onDuplicate} onMount={onMount} output={output} onSlider={onSlider} />
      </>,
    );
  }
  flushSync(render);
  if (!input) throw new Error("The notebook editor did not mount");
  return {
    input,
    setOutput(items: readonly OutputItem[]) {
      output = items;
      render();
    },
    destroy: () => root.unmount(),
    setSelected(value: boolean) {
      if (kind !== "markdown" || selected === value) return;
      selected = value;
      flushSync(render);
    },
    setStatus(value: RunState, elapsed?: number) {
      if (status === value && elapsedMs === elapsed) return;
      status = value;
      elapsedMs = elapsed;
      render();
    },
    setIndex(value: number) {
      if (index === value) return;
      index = value;
      render();
    },
    setDisabled(value: boolean) {
      if (disabled === value) return;
      disabled = value;
      render();
    },
  };
}
