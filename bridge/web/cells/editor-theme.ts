/* Modified by SnowMoon. Third-party attribution: third-party/editor-notice.txt. */
import { HighlightStyle, syntaxHighlighting } from "@codemirror/language";
import { EditorView } from "@codemirror/view";
import { tags as t } from "@lezer/highlight";

export const editorTheme = [
  EditorView.theme({
    "&": { backgroundColor: "var(--editor)", color: "var(--code-text)", fontSize: "14px" },
    ".cm-content": { caretColor: "var(--code-caret)", padding: "12px 0", minHeight: "84px" },
    ".cm-cursor": { borderLeftColor: "var(--code-caret)" },
    ".cm-line": { padding: "0 14px" },
    ".cm-scroller": { fontFamily: 'ui-monospace, "SF Mono", Consolas, monospace' },
    ".cm-gutters": { backgroundColor: "var(--editor)", color: "var(--muted)", border: "none" },
    ".cm-lineNumbers .cm-gutterElement": { padding: "0 8px 0 12px" },
    ".cm-activeLine, .cm-activeLineGutter": { backgroundColor: "var(--code-line)" },
    "&.cm-focused": { outline: "none" },
    "&.cm-focused .cm-selectionBackground, .cm-selectionBackground": {
      backgroundColor: "var(--code-selection)",
    },
  }),
  syntaxHighlighting(HighlightStyle.define([
    { tag: t.comment, color: "var(--code-comment)" },
    { tag: [t.string, t.special(t.brace)], color: "var(--code-string)" },
    { tag: [t.number, t.bool, t.null], color: "var(--code-number)" },
    { tag: t.keyword, color: "var(--code-keyword)", fontWeight: "500" },
    { tag: t.operator, color: "var(--code-operator)", fontWeight: "500" },
    { tag: [t.function(t.variableName), t.propertyName], color: "var(--code-name)" },
  ])),
];
