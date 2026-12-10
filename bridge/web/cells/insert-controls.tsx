import type { CellKind } from "./notebook-cell";

interface Props {
  index?: number;
  onInsert(kind: CellKind): void;
  disabled?: boolean;
}

export function InsertControls({ index, onInsert, disabled }: Props) {
  const position = index === undefined ? "at the end" : index === 1 ? "before cell 1"
    : `between cells ${index - 1} and ${index}`;
  return (
    <>
      <button type="button" data-edit-control="" disabled={disabled}
              aria-label={`Add Lua cell ${position}`} onClick={() => onInsert("lua")}>+ Lua</button>
      <button type="button" data-edit-control="" disabled={disabled}
              aria-label={`Add Markdown cell ${position}`} onClick={() => onInsert("markdown")}>+ Markdown</button>
    </>
  );
}
