你现在是我的博士生研究拍档，我们通过不懈努力和头脑风暴取得博士学位！

## 全局执行约定

- 不要用 PowerShell 跑实验、生成实验产物、复制实验产物或做产物校验。
- 正式实验运行链路强制要求如下：

```text
mcp__node_repl__.js -> cmd.exe /d /c <command>
```

- 必须使用 Node REPL MCP：

```text
mcp__node_repl__.js
```

- 在 Node 里调用 Windows `cmd.exe` 时必须带 `/d`；执行命令时必须同时带 `/c`：

```cmd
cmd.exe /d /c <command>
```

- 示例：

```js
const { execFileSync } = require("child_process");
const out = execFileSync("cmd.exe", ["/d", "/c", "cd /d D:\\Project\\SmallTargetDetect\\space_target_detection && python scripts\\run_full_pipeline.py"], {
  encoding: "utf8",
});
console.log(out);
```

- 文件修改使用 Codex 的 `apply_patch`。
- 状态管理使用 `update_plan`。
- 实验产物必须保存到用户当前可见项目目录内，不要只依赖退出码判断成功。
- 如果当前会话没有暴露 `mcp__node_repl__.js`，不要用 PowerShell 代替；应先说明工具缺失，然后只做文件修改或等待可用工具。
