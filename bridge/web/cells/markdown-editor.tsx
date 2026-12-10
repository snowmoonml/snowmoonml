import { useLayoutEffect, useRef, useState } from "react";
import { renderMarkdown } from "../documents/html";
import type { CellInput } from "./cell-editor";

interface Props {
  code: string;
  label: string;
  editing: boolean;
  onChange(): void;
  onMount(input: CellInput): void;
}

export function MarkdownEditor({ code, label, editing, onChange, onMount }: Props) {
  const [source, setSource] = useState(code);
  const field = useRef<HTMLTextAreaElement>(null);

  useLayoutEffect(() => {
    const input = field.current;
    if (!input) return;
    onMount({
      get value() { return input.value; },
      focus: () => input.focus(),
      setReadOnly: (value) => { input.readOnly = value; },
    });
  }, [onMount]);

  return (
    <>
      <textarea ref={field} className="markdown-source" hidden={!editing}
                aria-label={label} placeholder="Write Markdown…" value={source}
                onChange={(event) => {
                  setSource(event.currentTarget.value);
                  onChange();
                }} />
      <div className="markdown-preview" hidden={editing}
           dangerouslySetInnerHTML={{ __html: editing ? "" : renderMarkdown(source) }} />
    </>
  );
}
