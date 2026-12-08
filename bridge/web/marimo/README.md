# Adapted marimo editor

Upstream is [marimo at 7d144ef](https://github.com/marimo-team/marimo/tree/7d144ef87bf3f85cc06b2130a07ae7c3b3db4aa9).
The Apache-2.0 license here applies to the upstream material. Adapted
files retain their copyright and identify the changes.

| Local file | Upstream source and retained behavior |
| --- | --- |
| `cell-editor.tsx` | `frontend/src/components/editor/cell/code/cell-editor.tsx`: CodeMirror editor lifecycle and execution callback, with local Lua language support. |
| `run-button.tsx` | `frontend/src/components/editor/cell/RunButton.tsx`: run button and freshness/availability variants, with the local session's states. |
| `notebook-cell.tsx` | `frontend/src/components/editor/notebook-cell.tsx`: cell tray, floating toolbar, and inline output placement. |
| `editor-theme.ts` | `frontend/src/core/codemirror/theme/{light,dark}.ts`: syntax highlighting tags and palettes, resolved with local theme variables. |

`mount-cell.tsx` is SnowMoon's adapter between the React cell and the
notebook controller. The browser uses the existing SnowMoon WebSocket
protocol. The marimo runtime and Python server are outside this port.
