import { useRef, useState, type Ref } from "react";
import { flushSync } from "react-dom";
import { createRoot } from "react-dom/client";
import { InsertControls } from "./cells/insert-controls";
import type { CellKind } from "./cells/notebook-cell";
import type { RunState } from "./cells/run-button";
import { defaultNotebookTitle, type FileState } from "./documents/files";
import { NotebookToolbar, type NotebookActions } from "./notebook-toolbar";
import { WorkspaceFiles, type WorkspaceView } from "./workspace";

type CellLink = { id: string; title: string; kind: CellKind; status: RunState; current: boolean };
type SidebarTab = "cells" | "files";

interface State {
  file: FileState;
  cellLinks: CellLink[];
  message: string;
  ready: boolean;
  working: boolean;
  executing: boolean;
  stopping: boolean;
}

interface Actions extends NotebookActions {
  appendCell(kind: CellKind): void;
  focusCell(id: string): void;
}

function ThemeButton() {
  const [dark, setDark] = useState(() => document.documentElement.dataset.theme === "dark");
  const label = dark ? "Switch to light theme" : "Switch to dark theme";
  return (
    <button type="button" id="theme-toggle" className="theme-toggle" aria-label={label} title={label}
            onClick={() => {
              const theme = dark ? "light" : "dark";
              document.documentElement.dataset.theme = theme;
              setDark(!dark);
              try { localStorage.setItem("snowmoon-theme", theme); }
              catch { /* The theme still applies to the current page. */ }
            }}>
      <svg className="moon-icon" viewBox="0 0 24 24" aria-hidden="true">
        <path d="M20.5 13A8.5 8.5 0 0 1 11 3.5 8.5 8.5 0 1 0 20.5 13z" />
      </svg>
      <svg className="sun-icon" viewBox="0 0 24 24" aria-hidden="true">
        <circle cx="12" cy="12" r="4" />
        <path d="M12 2v2m0 16v2M2 12h2m16 0h2M4.93 4.93l1.42 1.42m11.3 11.3 1.42 1.42m0-14.14-1.42 1.42m-11.3 11.3-1.42 1.42" />
      </svg>
    </button>
  );
}

function NotebookShell({ state, actions, workspaceRef }: {
  state: State; actions: Actions; workspaceRef: Ref<WorkspaceView>;
}) {
  const [hasWorkspace, setHasWorkspace] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [tab, setTab] = useState<SidebarTab>("cells");
  const sidebarToggle = useRef<HTMLButtonElement>(null);
  const tabs = useRef<HTMLDivElement>(null);

  function closeSidebar() {
    setSidebarOpen(false);
    sidebarToggle.current?.focus();
  }
  return (
    <>
      <header className="topbar">
        <div className="brand">
          <button type="button" ref={sidebarToggle} className="sidebar-toggle" aria-controls="notebook-sidebar"
                  aria-expanded={sidebarOpen} aria-label={sidebarOpen ? "Hide sidebar" : "Show sidebar"}
                  title={sidebarOpen ? "Hide sidebar" : "Show sidebar"} onClick={() => setSidebarOpen(!sidebarOpen)}>
            <svg width="17" height="17" viewBox="0 0 24 24" fill="none" stroke="currentColor"
                 strokeWidth="1.6" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
              <rect x="3" y="5" width="18" height="14" rx="2" /><path d="M9 5v14" />
            </svg>
          </button>
          <img className="brand-mark" src="/snowmoon-logo.png" alt="" width="29" height="29" />
          <span>Snowmoon</span>
        </div>
        <NotebookToolbar {...state} actions={actions} />
        <ThemeButton />
      </header>
      <div className="editor-layout" data-sidebar-open={sidebarOpen}>
        <aside className="sidebar" id="notebook-sidebar" aria-label="Notebook sidebar" hidden={!sidebarOpen}
               onKeyDown={(event) => {
                 if (event.key === "Escape") { event.preventDefault(); closeSidebar(); }
               }}>
            {hasWorkspace && (
              <div className="sidebar-tabs" role="tablist" aria-label="Sidebar views" ref={tabs}
                   onKeyDown={(event) => {
                     let next: SidebarTab;
                     if (event.key === "Home") next = "cells";
                     else if (event.key === "End") next = "files";
                     else if (event.key === "ArrowLeft" || event.key === "ArrowRight")
                       next = tab === "cells" ? "files" : "cells";
                     else return;
                     event.preventDefault();
                     setTab(next);
                     tabs.current?.querySelector<HTMLButtonElement>(`#${next}-tab`)?.focus();
                   }}>
                {(["cells", "files"] as const).map((item) => (
                  <button key={item} type="button" role="tab" id={`${item}-tab`} aria-controls={`${item}-panel`}
                          aria-selected={tab === item} tabIndex={tab === item ? 0 : -1} onClick={() => setTab(item)}>
                    {item === "cells" ? "Cells" : "Project files"}
                  </button>
                ))}
              </div>
            )}
          <div id="cells-panel" role={hasWorkspace ? "tabpanel" : undefined}
               aria-labelledby={hasWorkspace ? "cells-tab" : undefined} hidden={tab !== "cells"}>
            <nav className="outline" aria-label="Notebook outline">
              {!hasWorkspace && <h2>Cells</h2>}
              <ol>
                {state.cellLinks.map(({ id, title, kind, status, current }, index) => (
                  <li key={id}>
                    <a href={`#${id}`} aria-current={current ? "location" : undefined}
                       aria-label={title ? `Cell ${index + 1}: ${title}` : `Cell ${index + 1}`}
                       data-state={status} title={title || undefined} onClick={(event) => {
                         if (event.metaKey || event.ctrlKey || event.shiftKey || event.altKey) return;
                         event.preventDefault();
                         actions.focusCell(id);
                       }}>
                      <svg width="15" height="15" viewBox="0 0 20 20" fill="none" stroke="currentColor"
                           strokeWidth="1.35" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
                        {kind === "lua" ? <path d="m6 6-4 4 4 4m8-8 4 4-4 4m-3-9-2 10" />
                          : <path d="M5 5h10M5 10h10M5 15h7" />}
                      </svg>
                      <span className={kind === "lua" && title ? "outline-code" : undefined}>
                        {title || `Cell ${index + 1}`}
                      </span>
                    </a>
                  </li>
                ))}
              </ol>
            </nav>
          </div>
          <div id="files-panel" role={hasWorkspace ? "tabpanel" : undefined}
               aria-labelledby={hasWorkspace ? "files-tab" : undefined} hidden={tab !== "files"}>
            <WorkspaceFiles ref={workspaceRef} onAvailability={setHasWorkspace} />
          </div>
        </aside>
        <main className="canvas">
          <div id="cells">
            <div className="cell-gap" id="end-gap">
              <InsertControls onInsert={actions.appendCell} disabled={state.working} />
            </div>
          </div>
        </main>
      </div>
      <footer className="statusbar">
        <div className="status-messages">
          <span id="status" role="status">{state.message}</span>
          <span id="file-status" role="status">{state.file.message}</span>
        </div>
        <div className="status-tools">
          <span className="shortcut"><kbd>Shift</kbd> <kbd>Enter</kbd> Run cell</span>
          <span className="connection" id="connection" data-connected={state.ready}
                title={state.ready ? "Local LuaJIT connected" : "Local LuaJIT disconnected"}>Local LuaJIT</span>
        </div>
      </footer>
    </>
  );
}

export function mountNotebookShell(host: HTMLElement, actions: Actions) {
  const root = createRoot(host);
  const workspaceRef = { current: null as WorkspaceView | null };
  let state: State = {
    file: { name: defaultNotebookTitle, message: "", busy: false },
    cellLinks: [],
    message: "Connecting…",
    ready: false,
    working: false,
    executing: false,
    stopping: false,
  };
  function render() { root.render(<NotebookShell state={state} actions={actions} workspaceRef={workspaceRef} />); }
  flushSync(render);
  return {
    update(patch: Partial<State>) {
      state = { ...state, ...patch };
      render();
    },
    refreshWorkspace() { workspaceRef.current?.refresh(); },
  };
}
