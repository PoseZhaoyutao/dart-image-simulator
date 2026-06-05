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
