import { useEffect, useLayoutEffect, useRef, useState, type ReactNode } from "react";
import type { FileState } from "./documents/files";

export interface NotebookActions {
  create(): void;
  rename(title: string): boolean;
  open(chooseFile: () => void): void;
  openFile(file: File): void;
  save(asCopy: boolean): void;
  exportNotebook(): void;
  exportHtml(): void;
  run(restart: boolean): void;
  reset(): void;
  stop(): void;
}

function ToolbarMenu({ label, children }: { label: string; children: ReactNode }) {
  const details = useRef<HTMLDetailsElement>(null);
  const trigger = useRef<HTMLElement>(null);

  function close(restoreFocus = false) {
    if (details.current) details.current.open = false;
    if (restoreFocus) trigger.current?.focus();
  }

  useEffect(() => {
    const dismiss = (event: PointerEvent) => {
      const menu = details.current;
      if (menu?.open && event.target instanceof Node && !menu.contains(event.target)) menu.open = false;
    };
    document.addEventListener("pointerdown", dismiss);
    return () => document.removeEventListener("pointerdown", dismiss);
  }, []);

  return (
    <details className="toolbar-menu" ref={details}
             onBlur={(event) => {
               if (event.relatedTarget instanceof Node && !event.currentTarget.contains(event.relatedTarget)) close();
             }}
             onKeyDown={(event) => {
               if (event.key !== "Escape" || !details.current?.open) return;
               event.preventDefault();
               close(true);
             }}>
      <summary className="toolbar-button toolbar-icon" ref={trigger} aria-label={label} title={label}>
        <svg width="18" height="18" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
          <circle cx="5" cy="12" r="1.6" /><circle cx="12" cy="12" r="1.6" /><circle cx="19" cy="12" r="1.6" />
        </svg>
      </summary>
      <div className="toolbar-menu-items" onClick={(event) => {
        if (event.target instanceof Element && event.target.closest("button")) close(true);
      }}>
        {children}
      </div>
    </details>
  );
}

function NotebookTitle({ file, rename }: { file: FileState; rename: NotebookActions["rename"] }) {
  const [draft, setDraft] = useState<string | null>(null);
  const titleButton = useRef<HTMLButtonElement>(null);
  const restoreFocus = useRef(false);

  useLayoutEffect(() => {
    if (draft === null && restoreFocus.current) {
      restoreFocus.current = false;
      titleButton.current?.focus();
    }
  }, [draft]);

  function finish(refocus: boolean) {
    restoreFocus.current = refocus;
    setDraft(null);
  }

  if (draft !== null) {
    return (
      <form className="notebook-title-edit" onSubmit={(event) => {
        event.preventDefault();
        if (rename(draft)) finish(true);
      }}>
        <input aria-label="Notebook title" value={draft} enterKeyHint="done" autoFocus
               onFocus={(event) => event.currentTarget.select()}
               onChange={(event) => setDraft(event.currentTarget.value)}
               onBlur={(event) => {
                 if (rename(event.currentTarget.value)) finish(false);
               }}
               onKeyDown={(event) => {
                 if (event.key !== "Escape") return;
                 event.preventDefault();
                 finish(true);
               }} />
      </form>
    );
  }

  return (
    <h1 id="notebook-title">
      <button type="button" ref={titleButton} className="notebook-title-button" title="Rename notebook"
              disabled={file.busy} onClick={() => setDraft(file.name)}>
        <span>{file.name}</span>
      </button>
    </h1>
  );
}

interface Props {
  file: FileState;
  actions: NotebookActions;
  working: boolean;
  ready: boolean;
  executing: boolean;
  stopping: boolean;
}

export function NotebookToolbar({ file, actions, working, ready, executing, stopping }: Props) {
  const input = useRef<HTMLInputElement>(null);
  const run = useRef<HTMLButtonElement>(null);
  const stop = useRef<HTMLButtonElement>(null);
  const focusRunGroup = useRef(false);
  const runDisabled = working || !ready;

  useLayoutEffect(() => {
    if (!focusRunGroup.current) return;
    if (executing) stop.current?.focus();
    else {
      run.current?.focus();
      focusRunGroup.current = false;
    }
  }, [executing]);

  return (
    <div className="notebook-header">
      <NotebookTitle file={file} rename={actions.rename} />
      <div className="notebook-actions" role="group" aria-label="Notebook actions">
        <button type="button" className="toolbar-button" id="save-notebook" aria-label="Save" title="Save"
                disabled={file.busy} onClick={() => actions.save(false)}>
          <svg viewBox="0 0 16 16" width="15" height="15" fill="none" stroke="currentColor"
               strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
            <path d="M3 2.5h8l2.5 2.5v8.5h-11v-11zM5.5 2.5v4h5v-4M5 13.5v-4h6v4" />
          </svg>
          <span className="toolbar-caption">Save</span>
        </button>
        <input type="file" ref={input} accept=".ipynb" hidden onChange={(event) => {
          const file = event.currentTarget.files?.[0];
          event.currentTarget.value = "";
          if (file) actions.openFile(file);
        }} />
        <button type="button" ref={run} className="toolbar-button" id="run-all" disabled={runDisabled} aria-label="Run all" title="Run all"
                hidden={executing} onClick={() => {
                  focusRunGroup.current = true;
                  actions.run(false);
                }}>
          <svg viewBox="0 0 16 16" width="13" height="13" aria-hidden="true">
            <path fill="currentColor" d="M5 2.8a.5.5 0 0 0-.75.43v9.54a.5.5 0 0 0 .75.43l8-4.77a.5.5 0 0 0 0-.86z" />
          </svg>
          <span className="toolbar-caption">Run all</span>
        </button>
        <button type="button" ref={stop} className="toolbar-button" id="stop" disabled={stopping}
                hidden={!executing} onClick={() => {
                  focusRunGroup.current = true;
                  actions.stop();
                }}>Stop</button>
        <ToolbarMenu label="Notebook options">
          <span className="toolbar-menu-label">Notebook</span>
          <button type="button" disabled={file.busy || working}
                  onClick={() => actions.open(() => input.current?.click())}>Open…</button>
          <button type="button" disabled={file.busy || working} onClick={actions.create}>New notebook</button>
          <button type="button" disabled={file.busy} onClick={() => actions.save(true)}>Save As…</button>
          <button type="button" disabled={file.busy} onClick={actions.exportNotebook}>Export .ipynb</button>
          <button type="button" disabled={file.busy} onClick={actions.exportHtml}>Export HTML</button>
          <hr />
          <span className="toolbar-menu-label">LuaJIT</span>
          <button type="button" id="restart-run-all" disabled={runDisabled}
                  onClick={() => actions.run(true)}>Restart and run all</button>
          <button type="button" id="reset" disabled={runDisabled} onClick={actions.reset}>Reset kernel</button>
        </ToolbarMenu>
      </div>
    </div>
  );
}
