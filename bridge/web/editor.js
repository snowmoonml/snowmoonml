export function bindEditor(editor, run, changed) {
  let releaseTab = false;
  editor.addEventListener("input", changed);
  editor.addEventListener("blur", () => { releaseTab = false; });
  editor.addEventListener("keydown", (event) => {
    if (event.isComposing || editor.readOnly || event.ctrlKey || event.metaKey || event.altKey) return;
    if (event.key === "Escape") {
      releaseTab = true;
      return;
    }
    if (event.key === "Enter" && event.shiftKey) {
      event.preventDefault();
      run();
    } else if (event.key === "Tab" && !event.shiftKey && !releaseTab) {
      event.preventDefault();
      const start = editor.selectionStart;
      const lineStart = editor.value.slice(0, start).lastIndexOf("\n") + 1;
      const indent = " ".repeat(4 - (start - lineStart) % 4);
      editor.setRangeText(indent, start, editor.selectionEnd, "end");
      changed();
    }
    releaseTab = false;
  });
}
