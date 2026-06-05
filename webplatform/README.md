# Web Research Platform

Browser front-end that orchestrates the existing science modules
(`space_target_detection`, `tracking`, `navigation`, `dart_e2e`, top-level scripts)
without modifying them. Each stage runs as a subprocess against the modules'
canonical paths; outputs are snapshotted per experiment and browsable in the UI.

## Run

    python -m pip install -r webplatform/requirements.txt
    python -m uvicorn "webplatform.app:create_app" --factory --port 8077
    # open http://localhost:8077

## Stages / adapters
- `data_index`  — index a dataset (in-process)
- `simulation`  — space_target_detection/scripts/run_simulation.py
- `e2e_core`    — python -m dart_e2e.run  (calibration+detection+tracking+centroiding)
- `tracking`    — tracking/run_all.py
- `nav_od`      — python -m navigation.run
- `evaluation`  — eval_compare.py

## Built-in pipelines
- Full E2E (DART terminal): data_index → e2e_core → nav_od → evaluation
- Simulation only
- Tracking study

## Tests
    python -m pytest tests/webplatform/ -v

## Notes
- Single-worker queue: one experiment runs at a time (modules write to shared
  fixed output dirs; serialization avoids collisions).
- Real DART runs need `E:\Datasets\DART` mounted (read-only NASA inputs). Per
  AGENTS.md, kick off real experiments through the `node_repl` MCP → `cmd.exe /d /c`,
  not PowerShell.
- Set `WEBPLATFORM_SNAPSHOT_BULK=1` to also snapshot large raw frame/video dumps.
