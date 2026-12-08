/* Copyright 2026 Marimo. All rights reserved. */
// Adapted from marimo's components/editor/cell/RunButton.tsx under Apache-2.0.
// SnowMoon keeps the stale/ready/disabled variants for its sequential runner.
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
