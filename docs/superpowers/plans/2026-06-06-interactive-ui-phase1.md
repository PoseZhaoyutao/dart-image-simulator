# Interactive UI Overhaul — Phase 1 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Turn the `webplatform/` frontend into an interactive research UI — figure lightbox with zoom/pan, in-browser CSV tables, interactive Plotly charts, image galleries + comparison, a tabbed results browser with Markdown report rendering, a status/progress panel, and a redesigned dashboard — using a no-build ES-module frontend with locally-vendored libraries, plus one new backend CSV-data endpoint.

**Architecture:** Replace the single `static/app.js` with a native ES-module tree (`static/js/**`) loaded via `<script type="module">` (no bundler). Reusable components (lightbox, csvtable, chart, compare, statuspanel) are composed by per-route views. Vendored libs (`Plotly` basic, `@panzoom/panzoom`, `marked`) are committed under `static/vendor/` and exposed as globals. The only backend change is `GET /api/artifacts/{id}/data`, which parses a CSV artifact to JSON for the table viewer and charts. Science modules, runner, and registry are untouched.

**Tech Stack:** FastAPI (existing), Python `csv` (stdlib), vanilla JS ES modules, Plotly.js basic, @panzoom/panzoom, marked.js, pytest + Starlette TestClient.

---

## File Structure

```
webplatform/api/artifacts.py            # + GET /artifacts/{id}/data (CSV -> JSON)
webplatform/static/
  index.html                            # rewritten: loads vendored libs + /js/main.js
  css/style.css                         # new design system (replaces /style.css)
  js/main.js                            # bootstrap + hash router + rail wiring
  js/api.js                             # fetch/WS helpers (error-wrapped)
  js/components/lightbox.js             # full-size modal + wheel-zoom + drag-pan + arrows
  js/components/csvtable.js             # sortable CSV table (uses /data)
  js/components/chart.js                # Plotly chart builder from a CSV
  js/components/compare.js              # side-by-side + before/after slider
  js/components/statuspanel.js          # status pills + per-stage progress
  js/views/dashboard.js                 # landing dashboard
  js/views/datasets.js                  # upgraded datasets view
  js/views/run.js                       # upgraded run & monitor view
  js/views/results.js                   # tabbed results browser
  js/views/logs.js                      # upgraded logs view
  vendor/plotly.min.js                  # ~1 MB, committed once
  vendor/panzoom.min.js
  vendor/marked.min.js
  app.js                                # DELETED (replaced by js/ tree)
  style.css                             # DELETED (replaced by css/style.css)
tests/webplatform/test_api_artifact_data.py   # pytest for the /data endpoint
```

**Note on the static mount:** `webplatform/app.py` already mounts
`StaticFiles(directory=STATIC_DIR, html=True)` at `/`, so `/js/**`, `/css/style.css`,
and `/vendor/**` are served automatically with correct MIME types. No `app.py` change
is needed.

**Branch:** all work goes on a new branch `feat/interactive-ui-phase1` off `main`.
Every commit uses targeted `git add <paths>` (never `git add .`/`-A`).

---

## Task 1: Backend — `GET /api/artifacts/{id}/data` (CSV → JSON)

**Files:**
- Modify: `webplatform/api/artifacts.py`
- Test: `tests/webplatform/test_api_artifact_data.py`

- [ ] **Step 1: Create the branch**

Run:
```bash
git checkout -b feat/interactive-ui-phase1
```
Expected: switched to a new branch off `main`.

- [ ] **Step 2: Write the failing test**

`tests/webplatform/test_api_artifact_data.py`:
```python
import time

from fastapi.testclient import TestClient

from webplatform import db as db_mod, registry as R
from webplatform.app import create_app


def _client(tmp_path):
    app = create_app(db_path=str(tmp_path / "p.db"), store_root=str(tmp_path / "store"),
                     run_root=str(tmp_path), log_root=str(tmp_path / "logs"))
    return TestClient(app), str(tmp_path / "p.db")


def _run_echo(c):
    eid = c.post("/api/experiments", json={"name": "d", "stage_keys": ["fake_echo"],
                                           "params": {"message": "hi"}}).json()["id"]
    for _ in range(300):
        if c.get(f"/api/experiments/{eid}").json()["status"] in ("done", "failed"):
            break
        time.sleep(0.1)
    return eid


def test_data_parses_fake_echo_metrics_csv(tmp_path):
    c, _ = _client(tmp_path)
    eid = _run_echo(c)
    arts = c.get(f"/api/experiments/{eid}/artifacts").json()
    csv_art = next(a for a in arts if a["rel_path"].endswith("metrics.csv"))
    r = c.get(f"/api/artifacts/{csv_art['id']}/data")
    assert r.status_code == 200
    body = r.json()
    # fake_echo writes "k,v\n1,2\n"
    assert body["columns"] == ["k", "v"]
    assert body["rows"] == [["1", "2"]]
    assert set(body["numeric_columns"]) == {"k", "v"}
    assert body["total_rows"] == 1 and body["truncated"] is False


def test_data_rejects_non_csv(tmp_path):
    c, _ = _client(tmp_path)
    eid = _run_echo(c)
    arts = c.get(f"/api/experiments/{eid}/artifacts").json()
    txt = next(a for a in arts if a["rel_path"].endswith("result.txt"))
    assert c.get(f"/api/artifacts/{txt['id']}/data").status_code == 400


def test_data_404_for_unknown_id(tmp_path):
    c, _ = _client(tmp_path)
    assert c.get("/api/artifacts/99999/data").status_code == 404


def test_data_truncates_and_detects_mixed_columns(tmp_path):
    c, db_path = _client(tmp_path)
    # craft a CSV artifact directly via the registry on the same db file
    csv_path = tmp_path / "big.csv"
    lines = ["name,score"] + [f"row{i},{i*1.5}" for i in range(50)]
    csv_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    conn = db_mod.connect(db_path)
    eid = R.create_experiment(conn, name="x", dataset_id=None, pipeline_id=None,
                              stage_keys=["fake_echo"], params={})
    aid = R.add_artifact(conn, experiment_id=eid, stage_run_id=None, type="table",
                         rel_path="big.csv", store_path=str(csv_path), mime="text/csv")
    conn.close()
    body = c.get(f"/api/artifacts/{aid}/data?max_rows=10").json()
    assert body["columns"] == ["name", "score"]
    assert len(body["rows"]) == 10 and body["total_rows"] == 50
    assert body["truncated"] is True
    assert body["numeric_columns"] == ["score"]  # 'name' is non-numeric
```

- [ ] **Step 3: Run test to verify it fails**

Run: `python -m pytest tests/webplatform/test_api_artifact_data.py -v`
Expected: FAIL — the `/data` route does not exist (404 on the data endpoint; assertions error).

- [ ] **Step 4: Add the endpoint to `webplatform/api/artifacts.py`**

Add `import csv as _csv` to the imports, and append this route to the router:
```python
@router.get("/artifacts/{aid}/data")
def get_artifact_data(aid: int, max_rows: int = 2000, conn = Depends(get_conn)):
    """Parse a CSV artifact into JSON for the in-browser table viewer and charts."""
    art = R.get_artifact(conn, aid)
    if art is None or not os.path.exists(art.store_path):
        raise HTTPException(404, "artifact not found")
    mime = (art.mime or "").lower()
    is_csv = art.store_path.lower().endswith(".csv") or "csv" in mime
    if not is_csv:
        raise HTTPException(400, "artifact is not a CSV")
    cap = max(1, min(int(max_rows), 20000))

    with open(art.store_path, newline="", encoding="utf-8", errors="replace") as fh:
        reader = _csv.reader(fh)
        try:
            header = next(reader)
        except StopIteration:
            return {"columns": [], "rows": [], "numeric_columns": [],
                    "total_rows": 0, "truncated": False}
        rows: list[list[str]] = []
        total = 0
        for row in reader:
            total += 1
            if len(rows) < cap:
                rows.append(row)

    def _num(cell: str):
        s = (cell or "").strip()
        if s == "":
            return None  # unknown — doesn't disqualify the column
        try:
            float(s)
            return True
        except ValueError:
            return False

    numeric_columns: list[str] = []
    for ci, col in enumerate(header):
        seen = False
        numeric = True
        for row in rows[:200]:
            if ci < len(row):
                v = _num(row[ci])
                if v is False:
                    numeric = False
                    break
                if v is True:
                    seen = True
        if seen and numeric:
            numeric_columns.append(col)

    return {"columns": header, "rows": rows, "numeric_columns": numeric_columns,
            "total_rows": total, "truncated": total > len(rows)}
```

- [ ] **Step 5: Run test to verify it passes**

Run: `python -m pytest tests/webplatform/test_api_artifact_data.py -v`
Expected: PASS (4 tests).

- [ ] **Step 6: Run the full suite (no regressions)**

Run: `python -m pytest tests/webplatform/ -q`
Expected: PASS (37 tests).

- [ ] **Step 7: Commit**

```bash
git add webplatform/api/artifacts.py tests/webplatform/test_api_artifact_data.py
git commit -m "feat(webplatform): CSV artifact data endpoint for table/chart views"
```

---

## Task 2: Frontend scaffold — vendored libs, index, design system, router

**Files:**
- Create: `webplatform/static/vendor/plotly.min.js`, `panzoom.min.js`, `marked.min.js`
- Create: `webplatform/static/css/style.css`, `webplatform/static/js/main.js`, `webplatform/static/js/api.js`
- Create stub views: `webplatform/static/js/views/{dashboard,datasets,run,results,logs}.js`
- Rewrite: `webplatform/static/index.html`
- Delete: `webplatform/static/app.js`, `webplatform/static/style.css`

This task is UI scaffolding; verification is a live-server smoke check (no unit test).

- [ ] **Step 1: Download the vendored libraries**

Run:
```bash
mkdir -p webplatform/static/vendor webplatform/static/css webplatform/static/js/components webplatform/static/js/views
curl -fsSL https://cdn.plot.ly/plotly-basic-2.27.0.min.js -o webplatform/static/vendor/plotly.min.js
curl -fsSL https://unpkg.com/@panzoom/panzoom@4.5.1/dist/panzoom.min.js -o webplatform/static/vendor/panzoom.min.js
curl -fsSL https://cdn.jsdelivr.net/npm/marked@12.0.0/marked.min.js -o webplatform/static/vendor/marked.min.js
ls -la webplatform/static/vendor/
```
Expected: three non-empty `.js` files (plotly ~1 MB, panzoom ~10 KB, marked ~40 KB).

- [ ] **Step 2: Rewrite `webplatform/static/index.html`**

```html
<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Small Target Detection — Research Platform</title>
  <link rel="stylesheet" href="/css/style.css" />
  <script src="/vendor/plotly.min.js" defer></script>
  <script src="/vendor/panzoom.min.js" defer></script>
  <script src="/vendor/marked.min.js" defer></script>
</head>
<body>
  <div id="app">
    <nav id="rail">
      <div class="brand">🛰️ STD Platform</div>
      <div class="rail-group">WORKSPACE</div>
      <a class="rail-item" data-view="dashboard">🏠 Dashboard</a>
      <a class="rail-item" data-view="datasets">📁 Datasets</a>
      <a class="rail-item" data-view="run">🧪 Run / Experiments</a>
      <a class="rail-item" data-view="results">📊 Results</a>
      <a class="rail-item" data-view="logs">📜 Logs</a>
    </nav>
    <main id="main"></main>
  </div>
  <script type="module" src="/js/main.js"></script>
</body>
</html>
```

- [ ] **Step 3: Write `webplatform/static/css/style.css`** (design system + shell)

```css
:root {
  --bg: #0e1116; --panel: #161b22; --panel-2: #1c2230; --border: #232b39;
  --text: #d7dbe0; --muted: #8b95a5; --accent: #2f81f7; --accent-2: #1f6feb;
  --good: #2ea043; --warn: #d29922; --bad: #da3633; --running: #2f6fed;
  --radius: 9px; --shadow: 0 6px 24px rgba(0,0,0,.35);
}
* { box-sizing: border-box; }
body { margin: 0; background: var(--bg); color: var(--text);
  font-family: system-ui, -apple-system, "Segoe UI", sans-serif; font-size: 14px; }
a { color: var(--accent); text-decoration: none; }
#app { display: flex; min-height: 100vh; }
#rail { width: 220px; background: var(--panel); border-right: 1px solid var(--border);
  padding: 14px 12px; position: sticky; top: 0; height: 100vh; }
.brand { font-weight: 700; font-size: 16px; color: #fff; margin-bottom: 18px; }
.rail-group { font-size: 10px; letter-spacing: 1.5px; color: var(--muted); margin: 14px 4px 6px; }
.rail-item { display: block; padding: 9px 10px; border-radius: 8px; cursor: pointer;
  color: var(--text); margin-bottom: 2px; transition: background .12s; }
.rail-item:hover { background: var(--panel-2); }
.rail-item.active { background: var(--accent-2); color: #fff; }
#main { flex: 1; padding: 22px 26px; overflow: auto; max-width: 100%; }
h1 { font-size: 20px; margin: 0 0 16px; font-weight: 650; }
h2 { font-size: 15px; margin: 18px 0 10px; color: #fff; }
.muted { color: var(--muted); }
.row { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 12px; }
.cards { display: grid; grid-template-columns: repeat(auto-fill, minmax(220px, 1fr)); gap: 12px; }
.card { background: var(--panel); border: 1px solid var(--border); border-radius: var(--radius);
  padding: 14px; }
.stat { font-size: 26px; font-weight: 700; color: #fff; }
.stat-label { color: var(--muted); font-size: 12px; margin-top: 2px; }
button { background: var(--accent-2); color: #fff; border: 0; padding: 9px 15px;
  border-radius: 8px; cursor: pointer; font-size: 13px; }
button:hover { background: var(--accent); }
button.secondary { background: var(--panel-2); border: 1px solid var(--border); }
button.tab { background: transparent; color: var(--muted); border-bottom: 2px solid transparent;
  border-radius: 0; padding: 8px 12px; }
button.tab.active { color: #fff; border-bottom-color: var(--accent); }
input, select { background: #0c0f14; color: var(--text); border: 1px solid var(--border);
  padding: 8px 10px; border-radius: 8px; }
table { border-collapse: collapse; width: 100%; font-size: 13px; }
th, td { text-align: left; padding: 7px 9px; border-bottom: 1px solid var(--border); white-space: nowrap; }
th { color: var(--muted); cursor: pointer; position: sticky; top: 0; background: var(--panel); }
th .badge { font-size: 9px; color: var(--accent); margin-left: 4px; }
.tablewrap { max-height: 60vh; overflow: auto; border: 1px solid var(--border); border-radius: 8px; }
.tabs { display: flex; gap: 4px; border-bottom: 1px solid var(--border); margin-bottom: 14px; }
.gallery { display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr)); gap: 12px; }
.thumb { background: var(--panel); border: 1px solid var(--border); border-radius: 8px;
  padding: 6px; cursor: zoom-in; }
.thumb img { width: 100%; border-radius: 5px; display: block; }
.thumb .cap { font-size: 10px; color: var(--muted); margin-top: 4px; word-break: break-all; }
.chips { display: flex; gap: 4px; margin: 10px 0; flex-wrap: wrap; }
.chip { padding: 5px 9px; border-radius: 6px; font-size: 11px; background: var(--panel-2);
  border: 1px solid var(--border); }
.chip.done { background: #112b16; border-color: var(--good); color: #7ee2a0; }
.chip.running { background: #112244; border-color: var(--running); color: #9cc4ff; }
.chip.failed { background: #2b1212; border-color: var(--bad); color: #ff9b94; }
.chip.pending, .chip.queued { opacity: .6; }
.pill { padding: 2px 9px; border-radius: 999px; font-size: 11px; border: 1px solid var(--border); }
.pill.done { color: #7ee2a0; border-color: var(--good); }
.pill.running { color: #9cc4ff; border-color: var(--running); }
.pill.failed { color: #ff9b94; border-color: var(--bad); }
.pill.queued { color: var(--muted); }
.progress { height: 7px; background: var(--panel-2); border-radius: 999px; overflow: hidden; }
.progress > span { display: block; height: 100%; background: var(--accent); transition: width .3s; }
.console { background: #06090d; color: #4ade80; font-family: ui-monospace, monospace;
  font-size: 12px; padding: 12px; border-radius: 8px; height: 260px; overflow: auto;
  white-space: pre-wrap; border: 1px solid var(--border); }
/* lightbox */
.lb-backdrop { position: fixed; inset: 0; background: rgba(0,0,0,.86); z-index: 50;
  display: flex; align-items: center; justify-content: center; }
.lb-stage { max-width: 92vw; max-height: 84vh; overflow: hidden; }
.lb-stage img { max-width: 92vw; max-height: 84vh; display: block; user-select: none; }
.lb-bar { position: fixed; top: 14px; right: 18px; display: flex; gap: 8px; z-index: 51; }
.lb-cap { position: fixed; bottom: 16px; left: 0; right: 0; text-align: center; color: #cbd3df; font-size: 12px; }
.lb-nav { position: fixed; top: 50%; transform: translateY(-50%); font-size: 34px; color: #fff;
  cursor: pointer; user-select: none; padding: 0 16px; opacity: .7; }
.lb-nav:hover { opacity: 1; } .lb-prev { left: 8px; } .lb-next { right: 8px; }
/* comparison slider */
.cmp { position: relative; width: 100%; max-width: 760px; overflow: hidden; border: 1px solid var(--border); border-radius: 8px; }
.cmp img { display: block; width: 100%; }
.cmp .over { position: absolute; inset: 0; overflow: hidden; }
.cmp .handle { position: absolute; top: 0; bottom: 0; width: 2px; background: var(--accent); cursor: ew-resize; }
.notice { color: var(--muted); padding: 10px; border: 1px dashed var(--border); border-radius: 8px; }
```

- [ ] **Step 4: Write `webplatform/static/js/api.js`**

```javascript
// Thin fetch/WS helpers. Every call is error-wrapped so one failed panel never
// blanks the page; callers catch and render a notice.
export async function getJSON(path) {
  const r = await fetch(path);
  if (!r.ok) throw new Error(`${r.status} ${path}`);
  return r.json();
}
export async function postJSON(path, body) {
  const r = await fetch(path, {
    method: "POST", headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!r.ok) throw new Error(`${r.status} ${path}`);
  return r.json();
}
export function artifactURL(id) { return `/api/artifacts/${id}`; }
export function artifactDataURL(id, maxRows = 2000) {
  return `/api/artifacts/${id}/data?max_rows=${maxRows}`;
}
export function openLogSocket(eid, onLine) {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws/experiments/${eid}/logs`);
  ws.onmessage = (e) => onLine(e.data);
  return ws;
}
export function el(html) {
  const t = document.createElement("template");
  t.innerHTML = html.trim();
  return t.content.firstElementChild;
}
export function esc(s) {
  return String(s ?? "").replace(/[&<>"']/g, (c) => (
    { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));
}
```

- [ ] **Step 5: Write `webplatform/static/js/main.js`** (router + rail) with stub views

```javascript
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
```

- [ ] **Step 6: Write the five stub views** (replaced/expanded in later tasks)

`webplatform/static/js/views/dashboard.js`:
```javascript
export async function viewDashboard(main) {
  main.innerHTML = `<h1>Dashboard</h1><div class="muted">Loading…</div>`;
}
```
`webplatform/static/js/views/datasets.js`:
```javascript
export async function viewDatasets(main) {
  main.innerHTML = `<h1>Datasets</h1><div class="muted">…</div>`;
}
```
`webplatform/static/js/views/run.js`:
```javascript
export async function viewRun(main) {
  main.innerHTML = `<h1>Run / Experiments</h1><div class="muted">…</div>`;
}
```
`webplatform/static/js/views/results.js`:
```javascript
export async function viewResults(main) {
  main.innerHTML = `<h1>Results</h1><div class="muted">…</div>`;
}
```
`webplatform/static/js/views/logs.js`:
```javascript
export async function viewLogs(main) {
  main.innerHTML = `<h1>Logs</h1><div class="muted">…</div>`;
}
```

- [ ] **Step 7: Delete the old single-file frontend**

Run:
```bash
git rm webplatform/static/app.js webplatform/static/style.css
```

- [ ] **Step 8: Smoke-check the new shell boots**

Run:
```bash
python -m uvicorn "webplatform.app:create_app" --factory --port 8091 &
sleep 4
curl -s -o /dev/null -w "index:%{http_code} " http://127.0.0.1:8091/
curl -s -o /dev/null -w "css:%{http_code} " http://127.0.0.1:8091/css/style.css
curl -s -o /dev/null -w "main:%{http_code} " http://127.0.0.1:8091/js/main.js
curl -s -o /dev/null -w "plotly:%{http_code} " http://127.0.0.1:8091/vendor/plotly.min.js
curl -s -o /dev/null -w "dash:%{http_code}\n" http://127.0.0.1:8091/js/views/dashboard.js
kill %1
```
Expected: all `200`.

- [ ] **Step 9: Commit**

```bash
git add webplatform/static/index.html webplatform/static/css webplatform/static/js webplatform/static/vendor
git commit -m "feat(webplatform): no-build ES-module frontend scaffold + vendored libs"
```

---

## Task 3: Status panel + Dashboard

**Files:**
- Create: `webplatform/static/js/components/statuspanel.js`
- Rewrite: `webplatform/static/js/views/dashboard.js`

- [ ] **Step 1: Write `webplatform/static/js/components/statuspanel.js`**

```javascript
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
```

- [ ] **Step 2: Rewrite `webplatform/static/js/views/dashboard.js`**

```javascript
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
```

- [ ] **Step 3: Smoke-check**

Run:
```bash
python -m uvicorn "webplatform.app:create_app" --factory --port 8092 &
sleep 4
curl -s -o /dev/null -w "statuspanel:%{http_code} " http://127.0.0.1:8092/js/components/statuspanel.js
curl -s -o /dev/null -w "pipelines:%{http_code}\n" http://127.0.0.1:8092/api/pipelines
kill %1
```
Expected: both `200`.

- [ ] **Step 4: Commit**

```bash
git add webplatform/static/js/components/statuspanel.js webplatform/static/js/views/dashboard.js
git commit -m "feat(webplatform): dashboard + live status panel"
```

---

## Task 4: Lightbox + image galleries

**Files:**
- Create: `webplatform/static/js/components/lightbox.js`

- [ ] **Step 1: Write `webplatform/static/js/components/lightbox.js`**

```javascript
import { el, esc } from "../api.js";

// openLightbox(images, startIndex): images = [{src, caption}]. Full-screen modal
// with wheel-zoom + drag-pan (vendored @panzoom/panzoom global), ←/→ nav, ESC close.
export function openLightbox(images, startIndex = 0) {
  if (!images.length) return;
  let i = Math.max(0, Math.min(startIndex, images.length - 1));
  const back = el(`<div class="lb-backdrop">
    <div class="lb-bar">
      <button class="secondary" data-act="zoomout">−</button>
      <button class="secondary" data-act="reset">reset</button>
      <button class="secondary" data-act="zoomin">+</button>
      <button class="secondary" data-act="close">✕</button>
    </div>
    <div class="lb-nav lb-prev">‹</div>
    <div class="lb-stage"><img/></div>
    <div class="lb-nav lb-next">›</div>
    <div class="lb-cap"></div></div>`);
  const img = back.querySelector("img");
  const cap = back.querySelector(".lb-cap");
  const stage = back.querySelector(".lb-stage");
  document.body.appendChild(back);

  let pz = null;
  function show() {
    img.src = images[i].src;
    cap.textContent = `${i + 1}/${images.length}  ·  ${images[i].caption || ""}`;
    if (window.Panzoom) {
      if (pz) pz.destroy();
      pz = window.Panzoom(img, { maxScale: 12, minScale: 1, contain: "outside" });
      stage.onwheel = pz.zoomWithWheel;
    }
  }
  function step(d) { i = (i + d + images.length) % images.length; show(); }
  function close() { document.removeEventListener("keydown", onKey); back.remove(); }
  function onKey(e) {
    if (e.key === "Escape") close();
    else if (e.key === "ArrowRight") step(1);
    else if (e.key === "ArrowLeft") step(-1);
  }
  back.querySelector(".lb-prev").onclick = () => step(-1);
  back.querySelector(".lb-next").onclick = () => step(1);
  back.addEventListener("click", (e) => { if (e.target === back) close(); });
  back.querySelector(".lb-bar").onclick = (e) => {
    const a = e.target.dataset.act; if (!a || !pz) { if (a === "close") close(); return; }
    if (a === "zoomin") pz.zoomIn();
    else if (a === "zoomout") pz.zoomOut();
    else if (a === "reset") pz.reset();
    else if (a === "close") close();
  };
  document.addEventListener("keydown", onKey);
  show();
}

// renderGallery(container, items): items = [{id, rel_path}]. Thumbnails that open
// the lightbox with the whole set, starting at the clicked image.
export function renderGallery(container, items) {
  if (!items.length) { container.innerHTML = `<div class="notice">No images.</div>`; return; }
  const images = items.map((a) => ({ src: `/api/artifacts/${a.id}`, caption: a.rel_path }));
  container.innerHTML = `<div class="gallery">${items.map((a, idx) =>
    `<div class="thumb" data-idx="${idx}">
       <img loading="lazy" src="/api/artifacts/${a.id}" alt="${esc(a.rel_path)}"/>
       <div class="cap">${esc(a.rel_path)}</div></div>`).join("")}</div>`;
  container.querySelectorAll(".thumb").forEach((t) =>
    t.addEventListener("click", () => openLightbox(images, Number(t.dataset.idx))));
}
```

- [ ] **Step 2: Smoke-check it serves**

Run:
```bash
python -m uvicorn "webplatform.app:create_app" --factory --port 8093 &
sleep 4
curl -s -o /dev/null -w "lightbox:%{http_code}\n" http://127.0.0.1:8093/js/components/lightbox.js
kill %1
```
Expected: `200`. (Behavioral verification of zoom/pan happens in the Task 8 browser check.)

- [ ] **Step 3: Commit**

```bash
git add webplatform/static/js/components/lightbox.js
git commit -m "feat(webplatform): lightbox with zoom/pan + image gallery"
```

---

## Task 5: CSV table viewer

**Files:**
- Create: `webplatform/static/js/components/csvtable.js`

- [ ] **Step 1: Write `webplatform/static/js/components/csvtable.js`**

```javascript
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
```

- [ ] **Step 2: Smoke-check it serves**

Run:
```bash
python -m uvicorn "webplatform.app:create_app" --factory --port 8094 &
sleep 4
curl -s -o /dev/null -w "csvtable:%{http_code}\n" http://127.0.0.1:8094/js/components/csvtable.js
kill %1
```
Expected: `200`.

- [ ] **Step 3: Commit**

```bash
git add webplatform/static/js/components/csvtable.js
git commit -m "feat(webplatform): in-browser sortable CSV table viewer"
```

---

## Task 6: Interactive Plotly charts

**Files:**
- Create: `webplatform/static/js/components/chart.js`

- [ ] **Step 1: Write `webplatform/static/js/components/chart.js`**

```javascript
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
```

- [ ] **Step 2: Smoke-check it serves**

Run:
```bash
python -m uvicorn "webplatform.app:create_app" --factory --port 8095 &
sleep 4
curl -s -o /dev/null -w "chart:%{http_code}\n" http://127.0.0.1:8095/js/components/chart.js
kill %1
```
Expected: `200`.

- [ ] **Step 3: Commit**

```bash
git add webplatform/static/js/components/chart.js
git commit -m "feat(webplatform): interactive Plotly chart builder from CSV"
```

---

## Task 7: Comparison component + complete tabbed Results view

**Files:**
- Create: `webplatform/static/js/components/compare.js`
- Rewrite: `webplatform/static/js/views/results.js`

- [ ] **Step 1: Write `webplatform/static/js/components/compare.js`**

```javascript
import { el, esc } from "../api.js";

// mountCompare(container, images): images = [{id, rel_path}]. Two dropdowns to pick a
// left/right image, shown as a draggable before/after slider.
export function mountCompare(container, images) {
  if (images.length < 2) {
    container.innerHTML = `<div class="notice">Need at least two images to compare.</div>`; return;
  }
  const opt = (a, sel) => `<option value="${a.id}" ${sel ? "selected" : ""}>${esc(a.rel_path)}</option>`;
  container.innerHTML = `<div class="row">
    <label>Left <select id="cl">${images.map((a, i) => opt(a, i === 0)).join("")}</select></label>
    <label>Right <select id="cr">${images.map((a, i) => opt(a, i === 1)).join("")}</select></label></div>
    <div class="cmp" id="cmp">
      <img id="base"/><div class="over" id="over"><img id="top"/></div>
      <div class="handle" id="handle"></div></div>`;
  const cmp = container.querySelector("#cmp");
  const base = container.querySelector("#base"), top = container.querySelector("#top");
  const over = container.querySelector("#over"), handle = container.querySelector("#handle");
  function setSrc() {
    base.src = `/api/artifacts/${container.querySelector("#cr").value}`;
    top.src = `/api/artifacts/${container.querySelector("#cl").value}`;
  }
  function setSplit(px) {
    const w = cmp.clientWidth, x = Math.max(0, Math.min(px, w));
    over.style.width = x + "px"; handle.style.left = x + "px";
    top.style.width = w + "px";
  }
  container.querySelector("#cl").onchange = setSrc;
  container.querySelector("#cr").onchange = setSrc;
  let drag = false;
  handle.addEventListener("mousedown", () => { drag = true; });
  window.addEventListener("mouseup", () => { drag = false; });
  cmp.addEventListener("mousemove", (e) => {
    if (drag) setSplit(e.clientX - cmp.getBoundingClientRect().left);
  });
  base.onload = () => setSplit(cmp.clientWidth / 2);
  setSrc();
}
```

- [ ] **Step 2: Rewrite `webplatform/static/js/views/results.js`** (tabbed browser)

```javascript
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
```

- [ ] **Step 3: Smoke-check both serve**

Run:
```bash
python -m uvicorn "webplatform.app:create_app" --factory --port 8096 &
sleep 4
curl -s -o /dev/null -w "compare:%{http_code} " http://127.0.0.1:8096/js/components/compare.js
curl -s -o /dev/null -w "results:%{http_code}\n" http://127.0.0.1:8096/js/views/results.js
kill %1
```
Expected: both `200`.

- [ ] **Step 4: Commit**

```bash
git add webplatform/static/js/components/compare.js webplatform/static/js/views/results.js
git commit -m "feat(webplatform): image comparison + tabbed results browser (figures/tables/charts/compare/reports)"
```

---

## Task 8: Upgrade Run / Datasets / Logs views + browser visual verification

**Files:**
- Rewrite: `webplatform/static/js/views/run.js`, `webplatform/static/js/views/datasets.js`, `webplatform/static/js/views/logs.js`

- [ ] **Step 1: Rewrite `webplatform/static/js/views/datasets.js`**

```javascript
import { getJSON, postJSON, esc } from "../api.js";

export async function viewDatasets(main) {
  async function refresh() {
    const ds = await getJSON("/api/datasets").catch(() => []);
    main.querySelector("#dstable").innerHTML = `<div class="tablewrap"><table>
      <thead><tr><th>id</th><th>name</th><th>kind</th><th>root</th><th>read-only</th></tr></thead>
      <tbody>${ds.map((d) => `<tr><td>${d.id}</td><td>${esc(d.name)}</td><td>${esc(d.kind)}</td>
        <td>${esc(d.root_path)}</td><td>${d.readonly ? "yes" : "no"}</td></tr>`).join("")}</tbody>
      </table></div>`;
  }
  main.innerHTML = `<h1>Datasets</h1>
    <div class="card"><div class="row" style="margin:0">
      <input id="dn" placeholder="name"/>
      <input id="dk" value="dart_terminal"/>
      <input id="dr" size="36" value="E:/Datasets/DART"/>
      <button id="addds">Add dataset</button></div></div>
    <div id="dstable" style="margin-top:14px"></div>`;
  main.querySelector("#addds").onclick = async () => {
    await postJSON("/api/datasets", { name: dn.value, kind: dk.value,
      root_path: dr.value, readonly: true }).catch(() => {});
    refresh();
  };
  refresh();
}
```

- [ ] **Step 2: Rewrite `webplatform/static/js/views/run.js`**

```javascript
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
```

- [ ] **Step 3: Rewrite `webplatform/static/js/views/logs.js`**

```javascript
import { getJSON, openLogSocket, esc } from "../api.js";

export async function viewLogs(main) {
  const exps = await getJSON("/api/experiments").catch(() => []);
  main.innerHTML = `<h1>Logs</h1>
    <div class="row"><label>Experiment
      <select id="lexp">${exps.map((e) => `<option value="${e.id}">#${e.id} ${esc(e.name)}</option>`).join("")}</select>
    </label></div><div class="console" id="console"></div>`;
  if (!exps.length) { main.querySelector("#console").textContent = "No experiments yet."; return; }
  const sel = main.querySelector("#lexp"), con = main.querySelector("#console");
  let ws = null;
  function attach() {
    con.textContent = "";
    if (ws) ws.close();
    ws = openLogSocket(sel.value, (line) => { con.textContent += line + "\n"; con.scrollTop = con.scrollHeight; });
  }
  sel.onchange = attach; attach();
}
```

- [ ] **Step 4: Full backend suite (no regressions)**

Run: `python -m pytest tests/webplatform/ -q`
Expected: PASS (37 tests).

- [ ] **Step 5: Browser visual verification (evidence required)**

Launch the server in the background:
```bash
python -m uvicorn "webplatform.app:create_app" --factory --port 8097 &
sleep 4
# seed a real artifact set so the Results tabs have content:
python -c "import urllib.request,json,time;
req=urllib.request.Request('http://127.0.0.1:8097/api/experiments',data=json.dumps({'name':'ui-demo','stage_keys':['fake_echo'],'params':{'message':'ui'}}).encode(),headers={'Content-Type':'application/json'});
print(urllib.request.urlopen(req).read().decode()); time.sleep(2)"
```
Then use the browser-preview MCP (`mcp__Claude_Preview__preview_start` on `http://127.0.0.1:8097`, or `mcp__Claude_in_Chrome__navigate`) to visually confirm and screenshot each:
- Dashboard renders with stat cards + recent-experiment status rows.
- Run view: start a `fake_echo` run; stage chip turns green, progress bar fills, log console streams.
- Results → **Tables**: the `metrics.csv` renders as a sortable table.
- Results → **Charts**: a Plotly chart renders and is interactive (hover/zoom).
- Results → **Figures**: clicking a thumbnail opens the lightbox; wheel-zoom + drag-pan work; ←/→ navigate; ESC closes. (Use a run that produced images, e.g. an `e2e_core`/`simulation` experiment if available, otherwise note that the gallery is empty for `fake_echo`.)
- Results → **Compare**: the before/after slider drags.
- Capture a screenshot of the dashboard and the charts tab as completion evidence. Stop the server (`kill %1`) when done.

- [ ] **Step 6: Commit**

```bash
git add webplatform/static/js/views/run.js webplatform/static/js/views/datasets.js webplatform/static/js/views/logs.js
git commit -m "feat(webplatform): upgraded run/datasets/logs views with progress + status"
```

---

## Self-Review

- **Spec coverage:**
  - `/data` endpoint → Task 1. ES-module split + vendored libs + index/css → Task 2.
  - Clickable full-size figures + zoom/pan + galleries → Task 4 (`lightbox.js`, `renderGallery`).
  - CSV viewable in-browser → Task 5 (`csvtable.js`) + Task 1 endpoint.
  - Interactive charts → Task 6 (`chart.js`, Plotly).
  - Image comparison → Task 7 (`compare.js`).
  - Browse results/logs/tables/reports (Markdown rendered) → Task 7 (`results.js` tabs + `marked`).
  - Progress indicators + task-status panels → Task 3 (`statuspanel.js`) + Task 8 (run progress bar/chips).
  - Dashboard layout + visual design → Task 3 (`dashboard.js`) + Task 2 (`css/style.css`).
  - More interaction throughout → Tasks 4–8 (sort, hover, drag, keyboard nav).
  - Overlay inspection → Task 7 compare slider (opacity/split of paired images), per spec §7.
  - Phase-2 items (tracking playback, processing chain, first-class sim preview) → intentionally absent.
- **Placeholder scan:** every code step contains full code; smoke steps give exact curl commands + expected `200`; the only non-pytest verification (frontend) is explicitly a live-smoke + browser-MCP visual check, per spec §5.
- **Type/interface consistency:** component exports are used consistently — `openLightbox(images,startIndex)` / `renderGallery(container,items)` (Task 4) consumed in Task 7; `mountCsvTable(container,id,{onPlot})` (Task 5) consumed in Task 7; `mountChart(container,id[,prefetched])` (Task 6) consumed in Task 7; `mountCompare(container,images)` (Task 7); `mountStatusPanel(container)` (Task 3) consumed in Task 3 dashboard; `getJSON/postJSON/artifactDataURL/openLogSocket/el/esc` (Task 2 `api.js`) used everywhere; `navigate()` exported by `main.js` (Task 2) used in `dashboard.js` (Task 3). The `/data` response shape `{columns, rows, numeric_columns, total_rows, truncated}` (Task 1) matches what `csvtable.js` and `chart.js` consume.
