/* Copyright 2026 Marimo. All rights reserved. */
// Adapted from marimo's components/editor/cell/code/cell-editor.tsx under
// Apache-2.0. SnowMoon mounts the editor eagerly and supplies Lua and run hooks.
import { defaultKeymap, history, historyKeymap, indentWithTab } from "@codemirror/commands";
import { indentUnit, StreamLanguage } from "@codemirror/language";
import { lua } from "@codemirror/legacy-modes/mode/lua";
import { Compartment, EditorState } from "@codemirror/state";
import { drawSelection, EditorView, highlightActiveLine, highlightActiveLineGutter, keymap, lineNumbers } from "@codemirror/view";
import { useLayoutEffect, useRef } from "react";
import { editorTheme } from "./editor-theme";

export interface CellInput {
  readonly value: string;
  focus(): void;
  setReadOnly(readOnly: boolean): void;
}

interface Props {
  code: string;
  label: string;
  onRun(): void;
  onChange(): void;
  onMount(input: CellInput): void;
}

const luaLanguage = StreamLanguage.define(lua);

export function CellEditor({ code, label, onRun, onChange, onMount }: Props) {
  const host = useRef<HTMLDivElement>(null);
  useLayoutEffect(() => {
    if (!host.current) return;
    const readOnly = new Compartment();
    const nonce = document.querySelector<HTMLMetaElement>('meta[name="editor-style-nonce"]')?.content ?? "";
    const state = EditorState.create({
      doc: code,
      extensions: [
        lineNumbers(), highlightActiveLine(), highlightActiveLineGutter(), drawSelection(), history(),
        luaLanguage, editorTheme, indentUnit.of("    "), EditorState.tabSize.of(4),
        readOnly.of(EditorState.readOnly.of(false)), EditorView.cspNonce.of(nonce),
        EditorView.contentAttributes.of({
          "aria-label": label, "aria-multiline": "true", spellcheck: "false",
        }),
        keymap.of([{
          key: "Shift-Enter",
          run: (view) => {
            if (!view.state.readOnly) onRun();
            return true;
          },
        }, indentWithTab, ...defaultKeymap, ...historyKeymap]),
        EditorView.updateListener.of((update) => {
          if (update.docChanged) onChange();
        }),
      ],
    });
    const view = new EditorView({ state, parent: host.current });
    onMount({
      get value() { return view.state.doc.toString(); },
      focus: () => view.focus(),
      setReadOnly: (value) => {
        if (view.state.readOnly !== value)
          view.dispatch({ effects: readOnly.reconfigure(EditorState.readOnly.of(value)) });
      },
    });
    return () => view.destroy();
  }, [code, label, onRun, onChange, onMount]);
  return <div ref={host} className="cm-host" />;
}
