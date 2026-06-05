const main = document.getElementById("main");
const api = (p, o) => fetch(p, o).then(r => r.ok ? r.json() : Promise.reject(r));

function setActive(view) {
  document.querySelectorAll(".rail-item").forEach(
    el => el.classList.toggle("active", el.dataset.view === view));
}
document.querySelectorAll(".rail-item").forEach(
  el => el.addEventListener("click", () => navigate(el.dataset.view)));

function navigate(view) {
  setActive(view);
  ({ datasets: viewDatasets, run: viewRun, results: viewResults, logs: viewLogs }[view]
    || viewRun)();
}

// ---- Datasets ----
async function viewDatasets() {
  const ds = await api("/api/datasets").catch(() => []);
  main.innerHTML = `<h1>Datasets</h1>
    <div class="row">
      <input id="dn" placeholder="name" />
      <input id="dk" placeholder="kind" value="dart_terminal" />
      <input id="dr" placeholder="root path" size="40" value="E:/Datasets/DART" />
      <button id="addds">Add dataset</button>
    </div>
    <table><thead><tr><th>id</th><th>name</th><th>kind</th><th>root</th><th>read-only</th></tr></thead>
    <tbody>${ds.map(d => `<tr><td>${d.id}</td><td>${d.name}</td><td>${d.kind}</td>
      <td>${d.root_path}</td><td>${d.readonly ? "yes" : "no"}</td></tr>`).join("")}</tbody></table>`;
  document.getElementById("addds").onclick = async () => {
    await api("/api/datasets", { method: "POST", headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: dn.value, kind: dk.value, root_path: dr.value, readonly: true }) });
    viewDatasets();
  };
}

// ---- Run / Experiments ----
let ws = null;
async function viewRun() {
  const [pipes, stages, exps] = await Promise.all([
    api("/api/pipelines"), api("/api/stages"), api("/api/experiments")]);
  main.innerHTML = `<h1>Run / Experiments</h1>
    <div class="row">
      <input id="exname" placeholder="experiment name" value="run-1" />
      <select id="mode">
        <option value="pipeline">Pipeline</option>
        <option value="stage">Single stage</option>
      </select>
      <select id="pipe">${pipes.map(p => `<option value="${p.id}">${p.name}</option>`).join("")}</select>
      <select id="stage" style="display:none">${stages.map(s =>
        `<option value="${s.key}">${s.stage_no} · ${s.title}</option>`).join("")}</select>
      <input id="limit" placeholder="--limit (optional)" size="14" />
      <button id="runbtn">Run</button>
    </div>
    <div class="chips" id="chips"></div>
    <div id="console"></div>
    <h1 style="margin-top:18px">Past experiments</h1>
    <table><thead><tr><th>id</th><th>name</th><th>stages</th><th>status</th></tr></thead>
    <tbody>${exps.map(e => `<tr><td>${e.id}</td><td>${e.name}</td>
      <td>${e.stage_keys.join(" → ")}</td><td>${e.status}</td></tr>`).join("")}</tbody></table>`;

  mode.onchange = () => {
    pipe.style.display = mode.value === "pipeline" ? "" : "none";
    stage.style.display = mode.value === "stage" ? "" : "none";
  };
  runbtn.onclick = startRun;
}

async function startRun() {
  const params = {};
  if (limit.value) params.limit = parseInt(limit.value, 10);
  const body = { name: exname.value, params };
  if (mode.value === "pipeline") body.pipeline_id = parseInt(pipe.value, 10);
  else body.stage_keys = [stage.value];
  const { id } = await api("/api/experiments",
    { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) });
  attachLogs(id);
  pollStatus(id);
}

function attachLogs(eid) {
  const c = document.getElementById("console");
  c.textContent = "";
  if (ws) ws.close();
  const proto = location.protocol === "https:" ? "wss" : "ws";
  ws = new WebSocket(`${proto}://${location.host}/ws/experiments/${eid}/logs`);
  ws.onmessage = ev => { c.textContent += ev.data + "\n"; c.scrollTop = c.scrollHeight; };
}

async function pollStatus(eid) {
  const detail = await api(`/api/experiments/${eid}`);
  const chips = document.getElementById("chips");
  if (chips) chips.innerHTML = detail.stage_keys.map(k => {
    const sr = (detail.stage_runs || []).find(s => s.stage_key === k);
    const st = sr ? sr.status : "pending";
    return `<div class="chip ${st}">${k}</div>`;
  }).join("");
  if (!["done", "failed"].includes(detail.status)) setTimeout(() => pollStatus(eid), 800);
}

// ---- Results browser ----
async function viewResults() {
  const exps = await api("/api/experiments");
  main.innerHTML = `<h1>Results</h1>
    <div class="row"><label>Experiment:
      <select id="rexp">${exps.map(e => `<option value="${e.id}">#${e.id} ${e.name} (${e.status})</option>`).join("")}</select>
    </label></div>
    <div id="rbody"></div>`;
  const load = async () => {
    const eid = rexp.value;
    const arts = await api(`/api/experiments/${eid}/artifacts`);
    const imgs = arts.filter(a => (a.mime || "").startsWith("image"));
    const tables = arts.filter(a => a.type === "table");
    const reports = arts.filter(a => a.type === "report");
    document.getElementById("rbody").innerHTML = `
      ${imgs.length ? `<h1>Figures & images</h1><div class="gallery">${imgs.map(a =>
        `<div class="card"><img src="/api/artifacts/${a.id}" loading="lazy" />
          <div class="cap">${a.stage_run_id ? "" : ""}${a.rel_path}</div></div>`).join("")}</div>` : ""}
      ${tables.length ? `<h1 style="margin-top:18px">Tables</h1>${tables.map(a =>
        `<div class="card"><div class="cap">${a.rel_path}</div>
          <a href="/api/artifacts/${a.id}" target="_blank">download CSV</a></div>`).join("")}` : ""}
      ${reports.length ? `<h1 style="margin-top:18px">Reports</h1>${reports.map(a =>
        `<div class="card"><a href="/api/artifacts/${a.id}" target="_blank">${a.rel_path}</a></div>`).join("")}` : ""}
      ${arts.length === 0 ? "<p>No artifacts yet.</p>" : ""}`;
  };
  rexp.onchange = load; load();
}

// ---- Logs ----
async function viewLogs() {
  const exps = await api("/api/experiments");
  main.innerHTML = `<h1>Logs</h1>
    <div class="row"><label>Experiment:
      <select id="lexp">${exps.map(e => `<option value="${e.id}">#${e.id} ${e.name}</option>`).join("")}</select>
    </label></div>
    <div id="console"></div>`;
  const attach = () => attachLogs(lexp.value);
  lexp.onchange = attach; attach();
}

navigate("run");
