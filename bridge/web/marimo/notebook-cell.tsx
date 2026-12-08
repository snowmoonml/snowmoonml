/* Copyright 2026 Marimo. All rights reserved. */
// Adapted from marimo's components/editor/notebook-cell.tsx under Apache-2.0.
// SnowMoon retains the cell tray, floating run toolbar, and inline output.
import type { Ref } from "react";
import { CellEditor, type CellInput } from "./cell-editor";
import { RunButton, type RunState } from "./run-button";

const statusLabel: Record<RunState, string> = {
  idle: "", running: "Running", ran: "Ran", stale: "Stale", error: "Error",
};

interface Props {
  index: number;
  code: string;
  status: RunState;
  disabled: boolean;
  onRun(): void;
  onChange(): void;
  onMount(input: CellInput): void;
  outputRef: Ref<HTMLDivElement>;
}

export function NotebookCell({ index, status, disabled, code, onRun, onChange, onMount, outputRef }: Props) {
  return (
    <div className="notebook-cell" data-status={status}>
      <div className="cell-meta">
        <span className="cell-label">Lua · {String(index).padStart(2, "0")}</span>
        <span className="cell-state">{statusLabel[status]}</span>
      </div>
      <div className="tray">
        <div className="cell-toolbar">
          <RunButton status={status} disabled={disabled} onClick={onRun} />
        </div>
        <CellEditor code={code} label={`Lua cell ${index}`} onRun={onRun}
                    onChange={onChange} onMount={onMount} />
      </div>
      <div className="output" ref={outputRef} aria-live="polite" />
    </div>
  );
}
