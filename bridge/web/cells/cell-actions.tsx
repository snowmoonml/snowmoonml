import { useRef } from "react";

interface Props {
  index: number;
  onMove(direction: -1 | 1): void;
  onDuplicate(): void;
  onDelete(): void;
}

export function CellActions({ index, onMove, onDuplicate, onDelete }: Props) {
  const menu = useRef<HTMLDetailsElement>(null);
  const summary = useRef<HTMLElement>(null);
  function close() {
    if (menu.current) menu.current.open = false;
  }

  return (
    <details className="cell-menu" ref={menu}
             onBlur={(event) => {
               if (!event.currentTarget.contains(event.relatedTarget)) close();
             }}
             onKeyDown={(event) => {
               if (event.key !== "Escape" || !menu.current?.open) return;
               event.preventDefault();
               summary.current?.focus();
               close();
             }}>
      <summary ref={summary} aria-label={`Cell ${index} actions`} title="Cell actions">
        <svg width="17" height="17" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
          <circle cx="5" cy="12" r="1.6" /><circle cx="12" cy="12" r="1.6" /><circle cx="19" cy="12" r="1.6" />
        </svg>
      </summary>
      <div className="cell-menu-items">
        <button type="button" data-edit-control="" data-move="up" onClick={() => { close(); onMove(-1); }}>Move up</button>
        <button type="button" data-edit-control="" data-move="down" onClick={() => { close(); onMove(1); }}>Move down</button>
        <button type="button" data-edit-control="" onClick={() => { close(); onDuplicate(); }}>Duplicate cell</button>
        <button type="button" className="cell-delete" data-edit-control="" aria-label={`Delete cell ${index}`}
                onClick={() => {
                  close();
                  summary.current?.focus();
                  onDelete();
                }}>Delete cell</button>
      </div>
    </details>
  );
}
