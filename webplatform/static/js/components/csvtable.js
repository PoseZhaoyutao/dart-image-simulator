import { getJSON, artifactDataURL, esc } from "../api.js";

// mountCsvTable(container, artifactId, {onPlot}): fetch parsed CSV, render a sortable
// scrollable table. If onPlot is given, adds a "Plot" button that calls onPlot().
export async function mountCsvTable(container, artifactId, opts = {}) {
  container.innerHTML = `<div class="muted">Loading table…</div>`;
  let data;
  try {
    data = await getJSON(artifactDataURL(artifactId, 5000));
  } catch (e) {
    container.innerHTML = `<div class="notice">Could not parse CSV (${esc(e.message)}).
      <a href="/api/artifacts/${artifactId}" target="_blank">Download raw</a></div>`;
    return;
  }
  const numeric = new Set(data.numeric_columns);
  let sortCol = -1, sortDir = 1;

  function render() {
    const rows = [...data.rows];
    if (sortCol >= 0) {
      const num = numeric.has(data.columns[sortCol]);
      rows.sort((a, b) => {
        const x = a[sortCol] ?? "", y = b[sortCol] ?? "";
        return (num ? (parseFloat(x) - parseFloat(y)) : String(x).localeCompare(y)) * sortDir;
      });
    }
    const head = data.columns.map((c, i) =>
      `<th data-c="${i}">${esc(c)}${numeric.has(c) ? '<span class="badge">#</span>' : ""}` +
      `${sortCol === i ? (sortDir > 0 ? " ▲" : " ▼") : ""}</th>`).join("");
    const body = rows.map((r) =>
      `<tr>${data.columns.map((_, i) => `<td>${esc(r[i] ?? "")}</td>`).join("")}</tr>`).join("");
    container.innerHTML =
      `${opts.onPlot ? `<div class="row"><button class="secondary" id="plotBtn">📈 Plot</button>` +
        `<span class="muted">${data.total_rows} rows${data.truncated ? " (truncated)" : ""}</span></div>` : ""}` +
      `<div class="tablewrap"><table><thead><tr>${head}</tr></thead><tbody>${body}</tbody></table></div>`;
    container.querySelectorAll("th").forEach((th) => th.onclick = () => {
      const c = Number(th.dataset.c);
      if (sortCol === c) sortDir *= -1; else { sortCol = c; sortDir = 1; }
      render();
    });
    if (opts.onPlot) {
      const b = container.querySelector("#plotBtn");
      if (b) b.onclick = () => opts.onPlot(data);
    }
  }
  render();
}
