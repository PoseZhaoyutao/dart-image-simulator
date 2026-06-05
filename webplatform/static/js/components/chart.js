import { getJSON, artifactDataURL, el, esc } from "../api.js";

// mountChart(container, artifactId[, prefetched]): controls to pick X + Y columns and
// chart type, rendering an interactive Plotly chart (zoom/pan/hover/legend). Falls
// back to a notice if Plotly is missing or there are no numeric columns.
export async function mountChart(container, artifactId, prefetched = null) {
  let data = prefetched;
  if (!data) {
    try { data = await getJSON(artifactDataURL(artifactId, 20000)); }
    catch (e) { container.innerHTML = `<div class="notice">No data (${esc(e.message)}).</div>`; return; }
  }
  if (!window.Plotly) { container.innerHTML = `<div class="notice">Plotly not loaded.</div>`; return; }
  if (!data.numeric_columns.length) {
    container.innerHTML = `<div class="notice">No numeric columns to plot.</div>`; return;
  }
  const cols = data.columns;
  const opt = (c) => `<option value="${esc(c)}">${esc(c)}</option>`;
  container.innerHTML = `<div class="row">
    <label>Type <select id="ck">
      <option value="scatter">line</option><option value="markers">scatter</option>
      <option value="bar">bar</option><option value="histogram">histogram</option></select></label>
    <label>X <select id="cx">${cols.map(opt).join("")}</select></label>
    <label>Y <select id="cy" multiple size="3">${data.numeric_columns.map(opt).join("")}</select></label>
    <button class="secondary" id="cplot">Plot</button></div>
    <div id="plot" style="height:430px"></div>`;
  const idx = (name) => cols.indexOf(name);
  const colData = (name) => data.rows.map((r) => r[idx(name)]);
  function draw() {
    const kind = container.querySelector("#ck").value;
    const xname = container.querySelector("#cx").value;
    const ynames = [...container.querySelector("#cy").selectedOptions].map((o) => o.value);
    const ys = ynames.length ? ynames : [data.numeric_columns[0]];
    const x = colData(xname).map(Number);
    const traces = ys.map((yn) => kind === "histogram"
      ? { type: "histogram", x: colData(yn).map(Number), name: yn, opacity: 0.7 }
      : { type: kind === "bar" ? "bar" : "scatter",
          mode: kind === "markers" ? "markers" : "lines+markers",
          x, y: colData(yn).map(Number), name: yn });
    window.Plotly.newPlot(container.querySelector("#plot"), traces, {
      margin: { t: 18, r: 12, b: 40, l: 50 }, paper_bgcolor: "transparent",
      plot_bgcolor: "transparent", font: { color: "#d7dbe0" },
      legend: { orientation: "h" }, xaxis: { title: xname }, barmode: "overlay",
    }, { responsive: true, displaylogo: false });
  }
  container.querySelector("#cplot").onclick = draw;
  draw();
}
