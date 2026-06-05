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
