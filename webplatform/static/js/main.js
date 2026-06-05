import { viewDashboard } from "./views/dashboard.js";
import { viewDatasets } from "./views/datasets.js";
import { viewRun } from "./views/run.js";
import { viewResults } from "./views/results.js";
import { viewLogs } from "./views/logs.js";

const main = document.getElementById("main");
const VIEWS = { dashboard: viewDashboard, datasets: viewDatasets, run: viewRun,
                results: viewResults, logs: viewLogs };

export function navigate(view) {
  const v = VIEWS[view] ? view : "dashboard";
  document.querySelectorAll(".rail-item").forEach(
    (el) => el.classList.toggle("active", el.dataset.view === v));
  location.hash = v;
  main.innerHTML = "";
  Promise.resolve(VIEWS[v](main)).catch((e) => {
    main.innerHTML = `<div class="notice">Failed to load view: ${e.message}</div>`;
  });
}

document.querySelectorAll(".rail-item").forEach(
  (el) => el.addEventListener("click", () => navigate(el.dataset.view)));
window.addEventListener("hashchange", () => navigate(location.hash.replace("#", "")));

navigate(location.hash.replace("#", "") || "dashboard");
