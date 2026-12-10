/* Modified by Snowmoon. Third-party attribution: third-party/editor-notice.txt. */
export type RunState = "idle" | "edited" | "running" | "ran" | "stale" | "error";

export function RunButton({ status, disabled, onClick }: {
  status: RunState;
  disabled: boolean;
  onClick(): void;
}) {
  const inactive = disabled || status === "running";
  return (
    <button className="cell-run" type="button" aria-label="Run cell"
            title="Run cell (Shift+Enter)"
            disabled={inactive} onClick={onClick}>
      <svg width="15" height="15" viewBox="0 0 24 24" fill="currentColor" aria-hidden="true">
        <path d="M8 4.8a.8.8 0 0 1 1.2-.69l11 6.4a1.7 1.7 0 0 1 0 2.98l-11 6.4A.8.8 0 0 1 8 19.2z" />
      </svg>
    </button>
  );
}
