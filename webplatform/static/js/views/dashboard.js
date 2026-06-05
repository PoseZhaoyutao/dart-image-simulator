import { getJSON, esc } from "../api.js";
import { mountStatusPanel } from "../components/statuspanel.js";
import { navigate } from "../main.js";

export async function viewDashboard(main) {
  main.innerHTML = `<h1>Research Platform Dashboard</h1>
    <div class="cards" id="stats"></div>
    <div class="row" style="margin-top:18px">
      <button id="goRun">▶ New experiment</button>
      <button class="secondary" id="goResults">📊 Browse results</button>
    </div>
    <h2>Recent experiments</h2><div id="recent"></div>`;
  document.getElementById("goRun").onclick = () => navigate("run");
  document.getElementById("goResults").onclick = () => navigate("results");

  const [datasets, pipelines, exps] = await Promise.all([
    getJSON("/api/datasets").catch(() => []),
    getJSON("/api/pipelines").catch(() => []),
    getJSON("/api/experiments").catch(() => []),
  ]);
  const done = exps.filter((e) => e.status === "done").length;
  const card = (n, l) => `<div class="card"><div class="stat">${n}</div>
    <div class="stat-label">${esc(l)}</div></div>`;
  document.getElementById("stats").innerHTML =
    card(datasets.length, "datasets") + card(pipelines.length, "pipelines") +
    card(exps.length, "experiments") + card(done, "completed");
  mountStatusPanel(document.getElementById("recent"));
}
