export function createSliders(change) {
  const views = new Map();

  function showValue(view, value) {
    view.value = value;
    view.input.value = value;
    view.readout.textContent = new Intl.NumberFormat(undefined, { maximumSignificantDigits: 12 }).format(value);
  }

  function render(message, output) {
    const { comm_id: id, target_name: target, data } = message;
    if (!output || target !== "snowmoon.slider" || !data) return;
    let view = views.get(id);
    if (!view) {
      const wrapper = document.createElement("div");
      wrapper.className = "slider";
      const label = document.createElement("label");
      const input = document.createElement("input");
      input.id = `slider-${id}`;
      input.type = "range";
      input.dataset.runControl = "";
      label.htmlFor = input.id;
      const readout = document.createElement("span");
      readout.className = "slider-value";
      wrapper.append(label, input, readout);
      view = { wrapper, label, input, readout, output, value: data.value };
      views.set(id, view);
      input.addEventListener("input", () => { readout.textContent = input.value; });
      input.addEventListener("change", async () => {
        await change(id, input.valueAsNumber, view.output);
        showValue(view, view.value);
      });
    }
    view.label.textContent = data.label;
    view.input.min = data.min;
    view.input.max = data.max;
    view.input.step = data.step;
    view.output = output;
    showValue(view, data.value);
    output.append(view.wrapper);
  }

  function update({ comm_id: id, data }) {
    const view = views.get(id);
    if (view && Number.isFinite(data?.value)) showValue(view, data.value);
  }

  return { render, update, clear: () => views.clear() };
}
