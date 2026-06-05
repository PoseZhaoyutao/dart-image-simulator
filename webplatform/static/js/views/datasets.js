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
