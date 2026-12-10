import { useCallback, useEffect, useImperativeHandle, useRef, useState, type Ref } from "react";
import { isObject } from "./documents/ipynb";

type Entry = { name: string; kind: "directory" | "file" };
type Directory = { name: string; entries: Entry[] };

function decodeDirectory(value: unknown): Directory {
  if (!isObject(value) || typeof value.name !== "string" || !Array.isArray(value.entries))
    throw new Error("The workspace returned an invalid file list.");
  const entries = value.entries.map((entry: unknown): Entry => {
    if (!isObject(entry) || typeof entry.name !== "string" ||
        (entry.kind !== "directory" && entry.kind !== "file"))
      throw new Error("The workspace returned an invalid file entry.");
    return { name: entry.name, kind: entry.kind };
  });
  return { name: value.name, entries };
}

function endpoint(route: "/workspace" | "/workspace/file", path: string[]): string {
  return route + "?" + new URLSearchParams({ path: path.join("/") });
}

async function responseError(response: Response): Promise<Error> {
  const body: unknown = await response.json().catch(() => null);
  return new Error(isObject(body) && typeof body.error === "string"
    ? body.error : `The workspace request failed (${response.status}).`);
}

export type WorkspaceView = { refresh(): void };

const icons = {
  back: "M7 3 2 8l5 5M2 8h12",
  search: "M11 7a4 4 0 1 1-8 0 4 4 0 0 1 8 0zm-1.2 2.8L14 14",
  upload: "M8 11V2M5 5l3-3 3 3M3 11v3h10v-3",
  folder: "M2 4h4l2 2h8v7H2z",
  file: "M4 2h6l3 3v9H4zM10 2v4h3",
  refresh: "M13.5 6.5A5.5 5.5 0 1 0 13 11m.5-8v4H9.5",
  download: "M8 2v8m-3-3 3 3 3-3M3 11v3h10v-3",
  copy: "M6 6h7v8H6zM3 11V3h7",
};

function FileIcon({ name }: { name: keyof typeof icons }) {
  return <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor"
              strokeWidth="1.2" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">
    <path d={icons[name]} />
  </svg>;
}

interface Props {
  ref: Ref<WorkspaceView>;
  onAvailability(available: boolean): void;
}

export function WorkspaceFiles({ ref, onAvailability }: Props) {
  const [listing, setListing] = useState<{ directory: Directory; path: string[] }>();
  const [status, setStatus] = useState("");
  const [importing, setImporting] = useState(false);
  const [query, setQuery] = useState("");
  const [filterOpen, setFilterOpen] = useState(false);
  const input = useRef<HTMLInputElement>(null);
  const filterToggle = useRef<HTMLButtonElement>(null);
  const location = useRef({ currentPath: [] as string[], destination: [] as string[], request: 0, enabled: false });
  const path = listing?.path ?? [];
  const entries = listing?.directory.entries ?? [];
  const normalized = query.trim().toLowerCase();
  const visible = entries.filter((entry) => entry.name.toLowerCase().includes(normalized));
  const folderPath = listing && [listing.directory.name, ...path].join("/");

  const browse = useCallback(async (target: string[], clearStatus = false) => {
    const state = location.current;
    state.destination = target;
    const sequence = ++state.request;
    try {
      const response = await fetch(endpoint("/workspace", target));
      if (response.status === 204) return;
      if (!response.ok) throw await responseError(response);
      const directory = decodeDirectory(await response.json());
      if (sequence !== state.request) return;
      state.enabled = true;
      state.currentPath = target;
      onAvailability(true);
      setListing({ directory, path: target });
      if (clearStatus) setStatus("");
    } catch (error) {
      if (sequence !== state.request) return;
      state.destination = state.currentPath;
      onAvailability(true);
      setStatus(error instanceof Error ? error.message : "Could not list workspace files.");
    }
  }, [onAvailability]);

  useEffect(() => { void browse([]); }, [browse]);
  useImperativeHandle(ref, () => ({
    refresh() {
      if (location.current.enabled) void browse(location.current.destination);
    },
  }), [browse]);

  function navigate(target: string[]) {
    setQuery("");
    void browse(target, true);
  }

  function closeFilter() {
    setFilterOpen(false);
    setQuery("");
  }

  async function copyPath(target: string[]) {
    try {
      await navigator.clipboard.writeText(target.join("/"));
      setStatus("Relative path copied");
    } catch {
      setStatus(`Relative path: ${target.join("/")}`);
    }
  }

  async function importFiles(selected: File[]) {
    if (!selected.length) return;
    const directory = path;
    setImporting(true);
    setStatus("Importing…");
    const failures: string[] = [];
    let imported = 0;
    try {
      for (const file of selected) {
        try {
          const response = await fetch(endpoint("/workspace/file", [...directory, file.name]), {
            method: "POST",
            headers: { "X-Snowmoon-Workspace": "1" },
            body: file,
          });
          if (!response.ok) throw await responseError(response);
          imported++;
        } catch (error) {
          failures.push(`${file.name}: ${error instanceof Error ? error.message : "Import failed."}`);
        }
      }
      await browse(location.current.destination);
      const success = imported === 1 ? "Imported 1 file." : `Imported ${imported} files.`;
      setStatus([imported ? success : "", ...failures].filter(Boolean).join(" "));
    } finally {
      setImporting(false);
    }
  }

  return (
    <div className="workspace-files">
      {folderPath && <p className="workspace-path" aria-label="Current folder">{folderPath}</p>}
      <div className="workspace-actions" role="group" aria-label="Project file actions">
        <button type="button" className="project-icon" aria-label="Back" disabled={path.length === 0}
                title="Back to parent folder" onClick={() => navigate(path.slice(0, -1))}>
          <FileIcon name="back" />
        </button>
        <button type="button" className="project-icon" aria-label="Filter files" title="Filter files"
                ref={filterToggle} disabled={!listing} aria-expanded={filterOpen}
                onClick={() => filterOpen ? closeFilter() : setFilterOpen(true)}>
          <FileIcon name="search" />
        </button>
        <button type="button" className="project-icon" aria-label="Import files" title="Import files"
                disabled={importing || !listing} onClick={() => input.current?.click()}>
          <FileIcon name="upload" />
        </button>
        <button type="button" className="project-icon" aria-label="Refresh files" title="Refresh files"
                onClick={() => void browse(location.current.destination, true)}><FileIcon name="refresh" /></button>
      </div>
      {filterOpen && (
        <input className="workspace-filter" type="search" aria-label="Filter files in this folder"
               placeholder="Filter files" value={query} autoFocus onChange={(event) => setQuery(event.currentTarget.value)}
               onKeyDown={(event) => {
                 if (event.key !== "Escape") return;
                 event.preventDefault();
                 event.stopPropagation();
                 closeFilter();
                 filterToggle.current?.focus();
               }} />
      )}
      <input ref={input} type="file" multiple hidden onChange={(event) => {
        const files = Array.from(event.currentTarget.files ?? []);
        event.currentTarget.value = "";
        void importFiles(files);
      }} />
      <ul className="workspace-entries" aria-label="Workspace files">
        {visible.map((entry) => {
          const target = [...path, entry.name];
          return (
            <li key={target.join("/")}>
              {entry.kind === "directory"
                ? <button type="button" className="workspace-entry" title={entry.name}
                          aria-label={`Open folder ${entry.name}`} onClick={() => navigate(target)}>
                    <FileIcon name="folder" /><span>{entry.name}</span>
                  </button>
                : <>
                    <span className="workspace-entry" title={entry.name}><FileIcon name="file" /><span>{entry.name}</span></span>
                    <button type="button" className="project-icon" title="Copy relative path"
                            aria-label={`Copy path for ${entry.name}`} onClick={() => void copyPath(target)}><FileIcon name="copy" /></button>
                    <a className="project-icon" title="Download file" aria-label={`Download ${entry.name}`}
                       href={endpoint("/workspace/file", target)} download={entry.name}><FileIcon name="download" /></a>
                  </>}
            </li>
          );
        })}
        {listing && !visible.length && (
          <li className="workspace-status">{entries.length ? "No files match your filter." : "This folder is empty."}</li>
        )}
      </ul>
      <p className="workspace-status" role="status">{status}</p>
    </div>
  );
}
