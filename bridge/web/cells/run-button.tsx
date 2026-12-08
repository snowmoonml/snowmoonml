/* Modified by SnowMoon. Third-party attribution: third-party/editor-notice.txt. */
export type RunState = "idle" | "running" | "ran" | "stale" | "error";

export function RunButton({ status, disabled, onClick }: {
  status: RunState;
  disabled: boolean;
  onClick(): void;
}) {
  const inactive = disabled || status === "running";
  const variant = inactive ? "disabled" : status === "stale" ? "stale" : "green";
  return (
    <button className="cell-run" type="button" aria-label="Run cell"
            title="Run cell (Shift+Enter)" data-variant={variant}
            disabled={inactive} onClick={onClick}>
      <span aria-hidden="true">▶</span>
    </button>
  );
}
