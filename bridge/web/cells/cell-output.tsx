import { useEffect, useId, useMemo, useRef, useState } from "react";
import { isObject, type JsonObject } from "../documents/ipynb";
import { displayOutput } from "../documents/output";

export type Slider = {
  id: string;
  label: string;
  min: number;
  max: number;
  step: number;
  value: number;
  active: boolean;
};
export type OutputItem = { entry: JsonObject } | { slider: Slider };
type Commit = (id: string, value: number) => Promise<void>;

export function readSlider({ comm_id: id, target_name: target, data }: JsonObject): Slider | undefined {
  if (typeof id !== "string" || target !== "snowmoon.slider" || !isObject(data)) return;
  const { label, min, max, step, value } = data;
  if (typeof label !== "string" || typeof min !== "number" || typeof max !== "number" ||
      typeof step !== "number" || typeof value !== "number" ||
      ![min, max, step, value].every(Number.isFinite) || max <= min || step <= 0) return;
  return { id, label, min, max, step, value, active: true };
}

const formatter = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 12 });

function SliderOutput({ slider, disabled, onCommit }: { slider: Slider; disabled: boolean; onCommit: Commit }) {
  const label = useId();
  const input = useRef<HTMLInputElement>(null);
  const [draft, setDraft] = useState<number>();
  useEffect(() => {
    const field = input.current;
    if (!field) return;
    // Commit once when the user releases the slider. Input events only update the readout.
    function change() {
      if (!field) return;
      void onCommit(slider.id, field.valueAsNumber).finally(() => setDraft(undefined));
    }
    field.addEventListener("change", change);
    return () => field.removeEventListener("change", change);
  }, [slider.id, onCommit]);

  const value = draft ?? slider.value;
  return (
    <div className="slider">
      <label htmlFor={label}>{slider.label}</label>
      <input ref={input} id={label} type="range" min={slider.min} max={slider.max} step={slider.step}
             disabled={disabled || !slider.active} value={value}
             onInput={(event) => setDraft(event.currentTarget.valueAsNumber)} readOnly />
      <span className="slider-value">{formatter.format(value)}</span>
    </div>
  );
}

function Output({ entry }: { entry: JsonObject }) {
  const output = useMemo(() => displayOutput(entry), [entry]);
  if (!output) return null;
  if (output.kind === "image") {
    const image = <img src={output.url} alt={output.alt} />;
    return output.caption ? <figure className="line-plot"><figcaption>{output.caption}</figcaption>{image}</figure> : image;
  }
  if (output.kind === "tensor") return (
    <figure className="tensor-output">
      <figcaption>{output.label}</figcaption>
      {output.rows.length > 0 && <div className="tensor-values">
        <table aria-label="Tensor values"><tbody>
          {output.rows.map((row, index) => <tr key={index}>
            {row.map((value, column) => <td key={column}>{value}</td>)}
          </tr>)}
        </tbody></table>
      </div>}
      {output.omitted > 0 ? <small>{output.omitted} values omitted</small>
        : output.rows.length === 0 && <small>Empty tensor</small>}
    </figure>
  );
  if (output.kind === "text") return <pre className={output.error ? "error" : undefined}>{output.text}</pre>;
  const location = /^cell (\d+):(\d+):\s*/.exec(output.message);
  return (
    <>
      <strong className="error-heading">{output.name === "SyntaxError" ? "Lua syntax error" : "Lua error"}</strong>
      <pre className="error">{location ? output.message.slice(location[0].length) : output.message}</pre>
      {location && <small className="error-location">Execution {location[1]} · line {location[2]}</small>}
    </>
  );
}

export function CellOutput({ items, disabled, onCommit }: {
  items: readonly OutputItem[];
  disabled: boolean;
  onCommit: Commit;
}) {
  return (
    <div className="output" aria-live="polite">
      {items.map((item, index) => "slider" in item
        ? <SliderOutput key={item.slider.id} slider={item.slider} disabled={disabled} onCommit={onCommit} />
        : <Output key={index} entry={item.entry} />)}
    </div>
  );
}
