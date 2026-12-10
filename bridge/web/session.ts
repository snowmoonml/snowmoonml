type RecordValue = Record<string, unknown>;

type Request =
  | { type: "execute"; code: string }
  | { type: "reset" }
  | { type: "slider"; id: string; value: number };

export type CellEvent =
  | { type: "stream"; content: { text: string; name: unknown } }
  | { type: "error"; content: { name: string; message: string; traceback: string[] } }
  | { type: "display_data"; content: { data: RecordValue } }
  | { type: "execute_result"; content: { data: RecordValue; executionCount: number } }
  | { type: "comm_open" | "comm_msg"; content: RecordValue };

type Completion = { succeeded: boolean; executionCount: number | null; elapsedMs?: number };

export class ExecutionStopped extends Error {
  constructor() { super("Execution stopped. LuaJIT state was reset."); }
}

type Pending = {
  receive?(event: CellEvent): void;
  resolve(result: Completion): void;
  reject(error: Error): void;
};

function isRecord(value: unknown): value is RecordValue {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

function cellEvent(type: unknown, content: unknown): CellEvent | undefined {
  if (!isRecord(content)) return;
  if (type === "stream" && typeof content.text === "string")
    return { type, content: { text: content.text, name: content.name } };
  if (type === "error" && typeof content.evalue === "string")
    return { type, content: {
      name: typeof content.ename === "string" ? content.ename : "",
      message: content.evalue,
      traceback: Array.isArray(content.traceback)
        ? content.traceback.filter((line): line is string => typeof line === "string") : [],
    } };
  if (type === "display_data" && isRecord(content.data)) return { type, content: { data: content.data } };
  if (type === "execute_result" && isRecord(content.data) && typeof content.execution_count === "number" &&
      Number.isSafeInteger(content.execution_count) && content.execution_count >= 0)
    return { type, content: { data: content.data, executionCount: content.execution_count } };
  if (type === "comm_open" || type === "comm_msg") return { type, content };
}

export class NotebookSession {
  private readonly socket = new WebSocket(`ws://${location.host}/session`);
  private pending?: Pending;

  constructor(onStatus: (ready: boolean) => void) {
    this.socket.addEventListener("open", () => onStatus(true));
    this.socket.addEventListener("close", () => {
      this.pending?.reject(new Error("Disconnected. Reload to start a new session."));
      this.pending = undefined;
      onStatus(false);
    });
    this.socket.addEventListener("message", ({ data }) => {
      const pending = this.pending;
      if (!pending || typeof data !== "string") return;
      try {
        const message: unknown = JSON.parse(data);
        if (!isRecord(message)) throw new Error("Invalid response from the kernel bridge");
        const event = cellEvent(message.type, message.content);
        if (event) pending.receive?.(event);
        if (message.type === "bridge_error") {
          throw new Error(typeof message.message === "string" ? message.message : "Kernel bridge error");
        }
        if (message.type === "stopped") throw new ExecutionStopped();
        if (message.type === "done" || message.type === "reset" || message.type === "slider_done") {
          this.pending = undefined;
          pending.resolve({
            succeeded: message.status !== "error",
            executionCount: typeof message.execution_count === "number" ? message.execution_count : null,
            elapsedMs: typeof message.elapsed_ms === "number" && Number.isFinite(message.elapsed_ms) &&
              message.elapsed_ms >= 0 ? message.elapsed_ms : undefined,
          });
        }
      } catch (error) {
        this.pending = undefined;
        pending.reject(error instanceof Error ? error : new Error("Kernel bridge error"));
      }
    });
  }

  get ready() { return this.socket.readyState === WebSocket.OPEN; }

  stop() {
    if (!this.ready || !this.pending) return false;
    this.socket.send(JSON.stringify({ type: "stop" }));
    return true;
  }

  request(message: Request, receive?: (event: CellEvent) => void): Promise<Completion> {
    return new Promise((resolve, reject) => {
      if (!this.ready || this.pending) {
        reject(new Error("Kernel session is unavailable"));
        return;
      }
      this.socket.send(JSON.stringify(message));
      this.pending = { receive, resolve, reject };
    });
  }
}
