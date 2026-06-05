import { getJSON, esc } from "../api.js";
import { renderGallery } from "../components/lightbox.js";
import { mountCsvTable } from "../components/csvtable.js";
import { mountChart } from "../components/chart.js";
import { mountCompare } from "../components/compare.js";

const TABS = ["Figures", "Tables", "Charts", "Compare", "Reports", "Logs"];

export async function viewResults(main) {
  const exps = await getJSON("/api/experiments").catch(() => []);
  main.innerHTML = `<h1>Results</h1>
    <div class="row"><label>Experiment
      <select id="rexp">${exps.map((e) =>
        `<option value="${e.id}">#${e.id} ${esc(e.name)} (${esc(e.status)})</option>`).join("")}</select>
    </label></div>
    <div class="tabs" id="tabs">${TABS.map((t, i) =>
      `<button class="tab ${i === 0 ? "active" : ""}" data-tab="${t}">${t}</button>`).join("")}</div>
    <div id="tabbody"></div>`;
  if (!exps.length) { document.getElementById("tabbody").innerHTML =
    `<div class="notice">No experiments yet.</div>`; return; }

  const sel = document.getElementById("rexp");
  const body = document.getElementById("tabbody");
  let arts = [], cur = "Figures";

  async function loadArtifacts() {
    arts = await getJSON(`/api/experiments/${sel.value}/artifacts`).catch(() => []);
    renderTab();
  }
  function imgs() { return arts.filter((a) => (a.mime || "").startsWith("image")); }
  function csvs() { return arts.filter((a) => a.rel_path.toLowerCase().endsWith(".csv")); }
  function reports() { return arts.filter((a) => a.rel_path.toLowerCase().endsWith(".md")); }

  function renderTab() {
    body.innerHTML = "";
    if (cur === "Figures") return renderGallery(body, imgs());
    if (cur === "Tables") return renderList(csvs(), (a, host) => mountCsvTable(host, a.id,
      { onPlot: () => switchTab("Charts", a.id) }));
    if (cur === "Charts") return renderChartPicker(csvs());
    if (cur === "Compare") return mountCompare(body, imgs());
    if (cur === "Reports") return renderReports(reports());
    if (cur === "Logs") return renderLogs();
  }
  function renderList(items, mountFn) {
    if (!items.length) { body.innerHTML = `<div class="notice">Nothing here.</div>`; return; }
    items.forEach((a) => {
      const h = document.createElement("div");
      h.className = "card"; h.style.marginBottom = "12px";
      h.innerHTML = `<h2 style="margin-top:0">${esc(a.rel_path)}</h2><div></div>`;
      body.appendChild(h); mountFn(a, h.lastElementChild);
    });
  }
  function renderChartPicker(items) {
    if (!items.length) { body.innerHTML = `<div class="notice">No CSVs to chart.</div>`; return; }
    body.innerHTML = `<div class="row"><label>CSV
      <select id="cpick">${items.map((a) => `<option value="${a.id}">${esc(a.rel_path)}</option>`).join("")}</select>
    </label></div><div id="chost"></div>`;
    const pick = body.querySelector("#cpick"), host = body.querySelector("#chost");
    const go = () => mountChart(host, pick.value);
    pick.onchange = go; go();
  }
  async function renderReports(items) {
    if (!items.length) { body.innerHTML = `<div class="notice">No reports.</div>`; return; }
    body.innerHTML = "";
    for (const a of items) {
      const card = document.createElement("div");
      card.className = "card"; card.style.marginBottom = "12px";
      const md = await fetch(`/api/artifacts/${a.id}`).then((r) => r.text()).catch(() => "");
      const html = window.marked ? window.marked.parse(md) : `<pre>${esc(md)}</pre>`;
      card.innerHTML = `<h2 style="margin-top:0">${esc(a.rel_path)}</h2>${html}`;
      body.appendChild(card);
    }
  }
  function renderLogs() {
    body.innerHTML = `<div class="muted">Open the Logs view for live streaming. Recent
      artifacts log lines are in the experiment's stage logs.</div>`;
  }
  function switchTab(tab, csvId) {
    cur = tab;
    document.querySelectorAll("#tabs .tab").forEach((b) =>
      b.classList.toggle("active", b.dataset.tab === tab));
    if (tab === "Charts" && csvId) {
      body.innerHTML = `<div id="chost"></div>`;
      import("../components/chart.js").then((m) => m.mountChart(body.querySelector("#chost"), csvId));
    } else renderTab();
  }

  document.querySelectorAll("#tabs .tab").forEach((b) =>
    b.onclick = () => switchTab(b.dataset.tab));
  sel.onchange = loadArtifacts;
  loadArtifacts();
}
