# Web Platform and Figure Visual Refresh

## Goal

Make the research web platform feel like a serious experiment operations console,
and make generated figures consistent with a high-impact journal visual standard.

## Web Direction

- Keep the existing FastAPI + static HTML/CSS/JS architecture.
- Replace the heavy dark dashboard with a light, dense, scan-friendly lab UI.
- Use compact navigation, clear state pills, responsive cards, tables, galleries,
  and console panels.
- Remove mojibake/emoji labels and use plain, durable scientific interface copy.
- Preserve all current API calls and view behavior.

## Figure Direction

- Keep Python/matplotlib as the exclusive plotting backend.
- Add a shared publication style module for typography, colors, spines, grids,
  and export behavior.
- Use restrained palettes: neutral ink/slate, blue/cyan method colors, and
  amber/red only for warning or error semantics.
- Continue emitting PNGs for the web platform and add SVG sidecars for editable
  manuscript use where practical.

## Verification

- Run the webplatform pytest suite.
- Regenerate the DART E2E, tracking, and navigation figure outputs through their
  existing terminal entrypoints.
- Start the local FastAPI app and report the URL.
