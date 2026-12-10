/* Modified by Snowmoon. Third-party attribution: third-party/editor-notice.txt. */
import { CellActions } from "./cell-actions";
import { CellEditor, type CellInput } from "./cell-editor";
import { CellOutput, type OutputItem } from "./cell-output";
import { MarkdownEditor } from "./markdown-editor";
import { RunButton, type RunState } from "./run-button";

export type CellKind = "lua" | "markdown";

const statusLabel: Record<RunState, string> = {
  idle: "", edited: "Edited", running: "Running", ran: "ran", stale: "Stale", error: "Error",
};

interface Props {
  kind: CellKind;
  index: number;
  code: string;
  status: RunState;
  elapsedMs?: number;
  disabled: boolean;
  selected: boolean;
  onRun(): void;
  onDelete(): void;
  onChange(): void;
  onMove(direction: -1 | 1): void;
  onDuplicate(): void;
  onMount(input: CellInput): void;
  output: readonly OutputItem[];
  onSlider(id: string, value: number): Promise<void>;
}

export function NotebookCell({
  kind, index, status, elapsedMs, disabled, selected, code, onRun, onDelete, onChange, onMove, onDuplicate, onMount, output, onSlider,
}: Props) {
  const language = kind === "lua" ? "Lua" : "Markdown";
  const label = `${language} cell ${index}`;
  return (
    <div className="notebook-cell" data-status={status} data-kind={kind}>
      <div className="cell-meta">
        {kind === "markdown" && <span className="cell-label">{language}</span>}
        <span className="cell-state">
          {status === "ran" && elapsedMs !== undefined ? `ran in ${(elapsedMs / 1000).toFixed(2)}s` : statusLabel[status]}
        </span>
        <CellActions index={index} onMove={onMove} onDuplicate={onDuplicate} onDelete={onDelete} />
      </div>
      {kind === "lua" && (
        <div className="cell-gutter"><RunButton status={status} disabled={disabled} onClick={onRun} /></div>
      )}
      <div className="cell-content">
        {kind === "lua"
        ? <div className="tray">
            <CellEditor code={code} label={label} onRun={onRun} onChange={onChange} onMount={onMount} />
          </div>
        : <MarkdownEditor code={code} label={label} editing={selected} onChange={onChange} onMount={onMount} />}
        <CellOutput items={output} disabled={disabled} onCommit={onSlider} />
      </div>
    </div>
  );
}
