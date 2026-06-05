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
