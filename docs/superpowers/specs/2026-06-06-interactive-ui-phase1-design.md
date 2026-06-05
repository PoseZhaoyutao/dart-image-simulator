# Interactive UI Overhaul — Phase 1 Design Spec

**Date:** 2026-06-06
**Status:** Approved (brainstorming) → ready for implementation planning
**Scope:** Phase 1 of transforming the `webplatform/` frontend into a richer, more
interactive research UI. Phase 2 (tracking playback + in-process processing-chain)
is a separate spec.

---

## 1. Goal & context

The platform (`webplatform/`) already runs the full simulation → processing → detection
→ tracking → navigation/OD → evaluation workflow and stores per-experiment artifacts.
Its current frontend (`static/index.html`, `static/style.css`, `static/app.js`, a
left-rail shell with Datasets / Run / Results / Logs) is functional but minimal:
figures are static thumbnails, CSVs are download-only, there are no interactive charts,
no zoom, no galleries/comparison, and limited progress feedback.

This phase makes the UI substantially more interactive and visually appealing, using a
**no-build** approach (native ES modules + locally-vendored JS libraries). The science
modules are not touched. Phase 2 features that need new runtime/backend work
(real-time-style tracking playback, the per-step processing chain) are explicitly
deferred.

### Decisions locked during brainstorming
- **Tracking real-time view** → playback + auto-refresh (Phase 2).
- **Charts/zoom** → Plotly.js + a small pan-zoom lib, **vendored locally** (offline,
  no build).
- **Processing chain** → in-process chain runner (Phase 2).
- **Phasing** → frontend-first (this spec), live features second.

---

## 2. Architecture

### No-build ES-module frontend
`static/app.js` is replaced by a focused module tree loaded via
`<script type="module">` (native browser modules — no bundler/toolchain):

```
static/
  index.html
  css/style.css                 # expanded design system (tokens, cards, layout, dashboard)
  js/main.js                    # bootstrap + hash router + left-rail wiring
  js/api.js                     # fetch + WebSocket helpers (JSON, error-wrapped)
  js/components/lightbox.js     # full-size image modal + wheel-zoom + drag-pan + arrow nav
  js/components/csvtable.js     # sortable, scrollable CSV table viewer (uses /data)
  js/components/chart.js        # Plotly chart builder from CSV columns
  js/components/compare.js      # image comparison: side-by-side + before/after slider
  js/components/statuspanel.js  # task-status pills + per-stage progress + progress bar
  js/views/dashboard.js         # landing dashboard (default route)
  js/views/datasets.js          # upgraded datasets view
  js/views/run.js               # upgraded Run & Monitor view
  js/views/results.js           # tabbed results browser
  js/views/logs.js              # upgraded logs view
  vendor/
    plotly.min.js               # Plotly basic bundle (~1 MB), committed once
    panzoom.min.js              # tiny pan/zoom lib
    marked.min.js               # Markdown → HTML for report rendering
```

Each component file has one responsibility and a small exported interface (e.g.
`openLightbox(images, startIndex)`, `mountCsvTable(el, artifactId)`,
`mountChart(el, artifactId)`, `mountCompare(el, leftId, rightId)`,
`mountStatusPanel(el)`). Views compose components; components do not know about views.

### Backend addition (only one)
`GET /api/artifacts/{id}/data?max_rows=2000` in `webplatform/api/artifacts.py`:
- Resolve artifact by id (reuse the per-request `get_conn` dependency).
- 404 if the artifact row/file is missing; **400** if it is not a CSV
  (extension `.csv` or text/csv mime).
- Parse with the stdlib `csv` module. Return:
  ```json
  {"columns": ["t","err"], "rows": [["0","0.31"], ...],
   "numeric_columns": ["t","err"], "total_rows": 1234, "truncated": true}
  ```
- `numeric_columns`: a column is numeric if every sampled non-empty cell parses as
  float. `rows` capped at `max_rows` (default 2000, clamped to a sane max e.g. 20000);
  `truncated` true when capped.

No new server state, no new tables, no runner/registry changes.

---

## 3. Components & feature mapping

| Component | Responsibility | Backs these requested features |
|---|---|---|
| `lightbox.js` | Click image → full-screen modal; wheel-zoom + drag-pan (panzoom); ←/→ to step within the gallery; ESC to close | clickable full-size figures; zoom/pan; overlay inspection (toggle a paired overlay image's opacity) |
| `csvtable.js` | Fetch `/data`, render sortable/scrollable table; numeric badges; truncation notice; "Plot" button | CSV viewable in-browser; browse tables |
| `chart.js` | Build a Plotly chart from a CSV: choose X + Y column(s) and type (line/scatter/bar/histogram); interactive zoom/pan/hover/legend; export-PNG | interactive charts (residuals, error curves, SNR/SSIM, runtime, OD error, histograms, time-series) |
| `compare.js` | Pick two image artifacts → side-by-side **and** draggable before/after slider; shared zoom | image comparison views |
| `statuspanel.js` | Per-experiment status pills (queued/running/done/failed); per-stage progress chips; animated progress bar + spinner; polls `/api/experiments` | progress indicators; task-status panels |
| `views/dashboard.js` | Landing page: recent experiments, status summary cards, counts (datasets/experiments/artifacts), quick links | dashboard layout; visual design |
| `views/results.js` | Experiment selector → tabs: **Figures** (gallery + lightbox) · **Tables** (csvtable) · **Charts** (chart) · **Reports** (`marked`-rendered `.md`) · **Logs** | browse results/logs/tables/reports; galleries |
| `views/run.js` / `datasets.js` / `logs.js` | Upgraded layouts with status panel, progress, polish | increased interaction; visual design |
| `css/style.css` | Design tokens (color/spacing/typography), cards, grid, dashboard, modal, tabs | overall visual appeal |

**Data flow:** views fetch structure from existing endpoints (`/api/experiments`,
`/api/experiments/{id}`, `/api/experiments/{id}/artifacts`, `/api/artifacts/{id}`) and
CSV contents from the new `/api/artifacts/{id}/data`; images load by artifact URL into
lightbox/gallery/compare; charts render client-side via vendored Plotly; reports render
client-side via vendored `marked`.

---

## 4. Error handling & graceful degradation
- `/data`: fails closed with clear 400/404 messages.
- Components degrade: unparseable CSV → "download raw" fallback; chart with no numeric
  columns → notice; lightbox/compare guard missing images; a missing vendored lib →
  friendly message, not a blank page.
- Every `fetch` is error-wrapped so one failed panel never blanks the whole view.

---

## 5. Testing & verification
- **pytest** for `/api/artifacts/{id}/data`: valid CSV (columns/rows/numeric/cap),
  non-CSV → 400, missing → 404, truncation flag. Reuse the existing `fake_echo`
  experiment which already produces `out/metrics.csv`.
- **Live-server smoke check:** launch uvicorn, run a `fake_echo` experiment, `curl`
  `/api/artifacts/{id}/data` and confirm each `js/**` module + `vendor/*` lib serves
  `200`.
- **Browser-preview MCP visual check:** open the app; exercise the lightbox, a CSV
  table, a Plotly chart, the comparison slider, the status panel, and the dashboard;
  capture screenshots as completion evidence.

---

## 6. Scope boundary
**In (Phase 1):** the `/data` endpoint; ES-module frontend split; lightbox + zoom/pan;
CSV table viewer; Plotly charts; galleries; comparison (side-by-side + slider); tabbed
results browser with Markdown report rendering; status/progress panel; redesigned
dashboard + visual system; vendored libs.

**Out (Phase 2 / later specs):** tracking playback animation + coordinate sidebar; the
in-process processing-chain runner + its stage/endpoint; promoting the simulation
preview to a first-class element in the Run view (it already appears as a gallery image
once `simulation` runs); auth; multi-user; mobile layout.

**Existing-code touch:** `static/app.js` is replaced by the `js/` module tree (it has
outgrown one file); `static/index.html` and `css/style.css` are rewritten for the new
shell; `webplatform/api/artifacts.py` gains the `/data` route. No science-module,
runner, or registry changes.

---

## 7. Open / deferred items
- Vendored Plotly is ~1 MB committed once (basic bundle covers line/scatter/bar/
  histogram — sufficient for the listed charts). If a chart type needs more, revisit in
  Phase 2.
- Overlay inspection in Phase 1 is opacity-blending of an already-paired overlay image
  (e.g. detection overlay vs base frame); arbitrary annotation overlays are Phase 2.
