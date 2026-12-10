import { exportHtml } from "./html";
import { isObject, readNotebook, writeNotebook, type NotebookDocument } from "./ipynb";

type Permission = { mode: "readwrite" };
type NotebookHandle = FileSystemFileHandle & {
  queryPermission(options: Permission): Promise<PermissionState>;
  requestPermission(options: Permission): Promise<PermissionState>;
  createWritable(options: { mode: "exclusive" }): Promise<FileSystemWritableFileStream>;
};
type PickerOptions = {
  types: { description: string; accept: Record<string, string[]> }[];
  excludeAcceptAllOption: boolean;
};
const browser = window as Window & {
  showOpenFilePicker?(options: PickerOptions): Promise<NotebookHandle[]>;
  showSaveFilePicker?(options: PickerOptions & { suggestedName: string }): Promise<NotebookHandle>;
};
const picker: PickerOptions = {
  types: [{ description: "Jupyter notebook", accept: { "application/x-ipynb+json": [".ipynb"] } }],
  excludeAcceptAllOption: true,
};
const permission: Permission = { mode: "readwrite" };
const draftKey = "snowmoon.notebook.draft";
export const defaultNotebookTitle = "Lua Notebook";

type Draft = { name: string; notebook: NotebookDocument };
type FileBinding = { handle: NotebookHandle; contents: string };

function notebookTitle(notebook: NotebookDocument) {
  const settings = notebook.metadata.snowmoon;
  if (isObject(settings) && typeof settings.title === "string") return settings.title.trim() || undefined;
}

function titleFromFilename(filename: string) {
  return filename.replace(/\.ipynb$/i, "").trim() || defaultNotebookTitle;
}

function readDraft(): Draft | undefined {
  for (const scope of ["sessionStorage", "localStorage"] as const) {
    try {
      const raw = window[scope].getItem(draftKey);
      if (!raw) continue;
      const draft: unknown = JSON.parse(raw);
      if (isObject(draft) && typeof draft.name === "string" && typeof draft.contents === "string")
        return { name: draft.name, notebook: readNotebook(draft.contents) };
    } catch {
      // A damaged or unavailable store does not prevent opening a file.
    }
  }
}

function download(name: string, contents: string, type: string) {
  const url = URL.createObjectURL(new Blob([contents], { type }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = name;
  anchor.click();
  window.setTimeout(() => URL.revokeObjectURL(url), 30_000);
}

interface Options {
  snapshot(): NotebookDocument;
  replace(notebook: NotebookDocument): Promise<void>;
  canReplace(): boolean;
  create(): NotebookDocument;
  onState(state: FileState): void;
}

export type FileState = { name: string; message: string; busy: boolean };

export function notebookFiles(options: Options) {
  let name = defaultNotebookTitle;
  let hasCustomTitle = false;
  let binding: FileBinding | undefined;
  let revision = 0;
  let saved = 0;
  let draftRevision = 0;
  let timer: number | undefined;
  let busy = false;
  let autoSavePaused = false;
  let message = "";

  function show(next: string) {
    message = next;
    publish();
  }

  function publish() {
    options.onState({ name, message, busy });
  }

  function snapshot() {
    const notebook = options.snapshot();
    if (!hasCustomTitle) return notebook;
    const settings = notebook.metadata.snowmoon;
    return {
      ...notebook,
      metadata: {
        ...notebook.metadata,
        snowmoon: { ...(isObject(settings) ? settings : {}), title: name },
      },
    };
  }

  function recoverDraft(): boolean {
    if (draftRevision === revision) return true;
    let stored = false;
    const draft = JSON.stringify({ name, contents: writeNotebook(snapshot()) });
    for (const scope of ["sessionStorage", "localStorage"] as const) {
      try {
        window[scope].setItem(draftKey, draft);
        stored = true;
      } catch {
        // Either store may be unavailable or full.
      }
    }
    if (stored) draftRevision = revision;
    return stored;
  }

  async function saveToFile(target: FileBinding) {
    const currentRevision = revision;
    const contents = writeNotebook(snapshot());
    const writable = await target.handle.createWritable({ mode: "exclusive" });
    try {
      if (await (await target.handle.getFile()).text() !== target.contents)
        throw new Error("The file changed on disk. Use Save As to keep a separate copy.");
      await writable.write(contents);
      await writable.close();
    } catch (error) {
      await writable.abort().catch(() => {});
      throw error;
    }
    target.contents = contents;
    binding = target;
    if (!hasCustomTitle) {
      const savedName = titleFromFilename(target.handle.name);
      if (name !== savedName) draftRevision = -1;
      name = savedName;
    }
    saved = currentRevision;
    recoverDraft();
    show(revision === saved ? "Saved to disk" : "Unsaved changes");
  }

  function schedule() {
    window.clearTimeout(timer);
    timer = window.setTimeout(() => {
      const stored = recoverDraft();
      if (revision === saved || busy) return;
      if (binding && !autoSavePaused) {
        void perform(async () => {
          if (!binding || await binding.handle.queryPermission(permission) !== "granted") {
            show(stored ? "Draft saved in browser" : "Unsaved changes");
            return;
          }
          await saveToFile(binding);
        }, (message) => { autoSavePaused = true; show(message); });
      } else if (!autoSavePaused) {
        show(stored ? "Draft saved in browser" : "Unsaved changes");
      }
    }, 700);
  }

  async function perform(action: () => Promise<void>, failure = show) {
    if (busy) return;
    busy = true;
    publish();
    const started = revision;
    try {
      await action();
    } catch (error) {
      if (!(error instanceof DOMException && error.name === "AbortError"))
        failure(error instanceof Error ? error.message : "Notebook file operation failed.");
    } finally {
      busy = false;
      publish();
      if (revision !== started && revision !== saved && !autoSavePaused) schedule();
    }
  }

  function confirmReplace() {
    return options.canReplace() &&
      (revision === saved || window.confirm("Switch notebooks? Changes since your last file save will be discarded."));
  }

  async function switchTo(notebook: NotebookDocument, filename?: string, target?: FileBinding) {
    if (!confirmReplace()) return;
    await options.replace(notebook);
    window.clearTimeout(timer);
    const title = notebookTitle(notebook);
    hasCustomTitle = title !== undefined;
    name = title ?? (filename ? titleFromFilename(filename) : defaultNotebookTitle);
    binding = target;
    autoSavePaused = false;
    saved = ++revision;
    recoverDraft();
    show(filename ? "Opened from disk" : "Unsaved notebook");
  }

  async function openFile(file: File, handle?: NotebookHandle) {
    const contents = await file.text();
    await switchTo(readNotebook(contents), file.name, handle && { handle, contents });
  }

  function save(asCopy: boolean) {
    void perform(async () => {
      if (binding && !asCopy) {
        if (await binding.handle.requestPermission(permission) !== "granted")
          throw new Error("Write access was declined. Use Save As to save a copy.");
        autoSavePaused = false;
        try {
          await saveToFile(binding);
        } catch (error) {
          autoSavePaused = true;
          throw error;
        }
      } else if (browser.showSaveFilePicker) {
        const handle = await browser.showSaveFilePicker({ ...picker, suggestedName: fileName(".ipynb") });
        await saveToFile({ handle, contents: await (await handle.getFile()).text() });
        autoSavePaused = false;
      } else {
        download(fileName(".ipynb"), writeNotebook(snapshot()), "application/x-ipynb+json");
        recoverDraft();
        show("Notebook download started");
      }
    });
  }

  function fileName(extension: string) {
    const base = titleFromFilename(name).replace(/[/\\:*?"<>|]/g, "-").replace(/[. ]+$/, "");
    return (base || defaultNotebookTitle) + extension;
  }

  function changed() {
    revision++;
    show("Unsaved changes");
    schedule();
  }

  const restored = readDraft();
  if (restored) {
    const title = notebookTitle(restored.notebook);
    hasCustomTitle = title !== undefined;
    name = title ?? (restored.name === "Untitled notebook" ? defaultNotebookTitle : titleFromFilename(restored.name));
    revision = draftRevision = 1;
    show("Draft restored · Save to choose a file");
  } else show("Unsaved notebook");

  document.addEventListener("keydown", (event) => {
    if ((event.metaKey || event.ctrlKey) && !event.altKey && event.key.toLowerCase() === "s") {
      event.preventDefault();
      if (!event.repeat) save(event.shiftKey);
    }
  }, { capture: true });
  window.addEventListener("pagehide", recoverDraft);
  return {
    restored: restored?.notebook,
    create() { void perform(() => switchTo(options.create())); },
    rename(title: string) {
      const next = title.trim();
      if (busy) return false;
      if (next && next !== name) {
        name = next;
        hasCustomTitle = true;
        changed();
      }
      return true;
    },
    open(chooseFile: () => void) {
      if (busy || !options.canReplace()) return;
      const open = browser.showOpenFilePicker?.bind(browser);
      if (!open) chooseFile();
      else void perform(async () => {
        const [handle] = await open(picker);
        if (handle) await openFile(await handle.getFile(), handle);
      });
    },
    openFile(file: File) { void perform(() => openFile(file)); },
    save,
    exportNotebook() {
      download(fileName(".ipynb"), writeNotebook(snapshot()), "application/x-ipynb+json");
      show("Notebook export started");
    },
    exportHtml() {
      void perform(async () => {
        download(fileName(".html"), exportHtml(snapshot(), name), "text/html");
        show("HTML export started");
      });
    },
    changed,
  };
}
