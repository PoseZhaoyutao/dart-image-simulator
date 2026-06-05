import { getJSON, el, esc } from "../api.js";

// Renders a live list of experiments with status pills + per-stage progress.
// Polls /api/experiments every 1.5s while mounted; stops when `el` detaches.
export function mountStatusPanel(container) {
  const box = el(`<div></div>`);
  container.appendChild(box);
  let alive = true;
  async function tick() {
    if (!alive || !document.body.contains(box)) { alive = false; return; }
    try {
      const exps = await getJSON("/api/experiments");
      box.innerHTML = exps.slice(0, 8).map(rowHTML).join("") ||
        `<div class="notice">No experiments yet.</div>`;
    } catch (e) {
      box.innerHTML = `<div class="notice">status unavailable: ${esc(e.message)}</div>`;
    }
    if (alive) setTimeout(tick, 1500);
  }
  function rowHTML(e) {
    const done = e.status === "done", run = e.status === "running";
    const total = (e.stage_keys || []).length || 1;
    const pct = done ? 100 : (run ? 50 : (e.status === "failed" ? 100 : 5));
    return `<div class="card" style="margin-bottom:8px">
      <div class="row" style="justify-content:space-between;margin:0">
        <b>#${e.id} ${esc(e.name)}</b>
        <span class="pill ${esc(e.status)}">${esc(e.status)}</span>
      </div>
      <div class="muted" style="font-size:11px;margin:4px 0">${(e.stage_keys||[]).join(" → ")}</div>
      <div class="progress"><span style="width:${pct}%"></span></div>
    </div>`;
  }
  tick();
  return () => { alive = false; };
}
