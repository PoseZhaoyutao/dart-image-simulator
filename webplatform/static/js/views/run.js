import { getJSON, postJSON, openLogSocket, esc } from "../api.js";

export async function viewRun(main) {
  const [pipes, stages, exps] = await Promise.all([
    getJSON("/api/pipelines"), getJSON("/api/stages"), getJSON("/api/experiments")]);
  main.innerHTML = `<h1>Run / Experiments</h1>
    <div class="card"><div class="row" style="margin:0">
      <input id="exname" value="run-1"/>
      <select id="mode"><option value="pipeline">Pipeline</option><option value="stage">Single stage</option></select>
      <select id="pipe">${pipes.map((p) => `<option value="${p.id}">${esc(p.name)}</option>`).join("")}</select>
      <select id="stage" style="display:none">${stages.map((s) =>
        `<option value="${s.key}">${s.stage_no} · ${esc(s.title)}</option>`).join("")}</select>
      <input id="limit" placeholder="--limit (optional)" size="12"/>
      <button id="runbtn">▶ Run</button></div></div>
    <div class="chips" id="chips"></div>
    <div class="progress" style="margin:8px 0"><span id="bar" style="width:0%"></span></div>
    <div class="console" id="console"></div>
    <h2>Past experiments</h2>
    <div class="tablewrap"><table><thead><tr><th>id</th><th>name</th><th>stages</th><th>status</th></tr></thead>
      <tbody id="past">${exps.map((e) => `<tr><td>${e.id}</td><td>${esc(e.name)}</td>
        <td>${(e.stage_keys||[]).join(" → ")}</td><td><span class="pill ${esc(e.status)}">${esc(e.status)}</span></td></tr>`).join("")}</tbody></table></div>`;

  const mode = main.querySelector("#mode");
  mode.onchange = () => {
    main.querySelector("#pipe").style.display = mode.value === "pipeline" ? "" : "none";
    main.querySelector("#stage").style.display = mode.value === "stage" ? "" : "none";
  };
  main.querySelector("#runbtn").onclick = start;

  let ws = null;
  async function start() {
    const params = {};
    const lim = main.querySelector("#limit").value;
    if (lim) params.limit = parseInt(lim, 10);
    const body = { name: main.querySelector("#exname").value, params };
    if (mode.value === "pipeline") body.pipeline_id = parseInt(main.querySelector("#pipe").value, 10);
    else body.stage_keys = [main.querySelector("#stage").value];
    const { id } = await postJSON("/api/experiments", body);
    const con = main.querySelector("#console"); con.textContent = "";
    if (ws) ws.close();
    ws = openLogSocket(id, (line) => { con.textContent += line + "\n"; con.scrollTop = con.scrollHeight; });
    poll(id);
  }
  async function poll(id) {
    const d = await getJSON(`/api/experiments/${id}`).catch(() => null);
    if (!d) return;
    const runs = d.stage_runs || [];
    main.querySelector("#chips").innerHTML = (d.stage_keys || []).map((k) => {
      const sr = runs.find((s) => s.stage_key === k);
      return `<div class="chip ${sr ? sr.status : "pending"}">${esc(k)}</div>`;
    }).join("");
    const total = (d.stage_keys || []).length || 1;
    const doneN = runs.filter((s) => s.status === "done").length;
    main.querySelector("#bar").style.width =
      (d.status === "done" ? 100 : Math.round((doneN / total) * 100)) + "%";
    if (!["done", "failed"].includes(d.status)) setTimeout(() => poll(id), 800);
  }
}
