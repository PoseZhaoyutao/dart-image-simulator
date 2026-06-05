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
