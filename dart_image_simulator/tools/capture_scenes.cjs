// Capture both refactored scenes of the workbench:
//   1) image-plane (default): relative 帧间隔, NO epoch
//   2) mission (SPICE): absolute [start, end] epoch PERIOD, NO cadence
// Usage: node tools/capture_scenes.cjs <port> <outDir>
const { chromium } = require("playwright-core");
const fs = require("node:fs/promises");
const path = require("node:path");

const EDGE = "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";

async function shoot(page, output) {
  await fs.mkdir(path.dirname(output), { recursive: true });
  await page.evaluate(() => window.scrollTo(0, 0));
  await page.waitForTimeout(400);
  const exceptions = await page.locator('[data-testid="stException"]').count();
  if (exceptions) throw new Error(`Streamlit rendered ${exceptions} exception block(s)`);
  await page.screenshot({ path: output, fullPage: true });
  const stat = await fs.stat(output);
  if (stat.size < 20000) throw new Error(`screenshot too small: ${stat.size} bytes`);
  console.log(`captured ${output} (${stat.size} bytes)`);
}

async function main() {
  const port = process.argv[2] || "8531";
  const outDir = path.resolve(process.argv[3] || "output/backend_showcase/gui_scenes");
  const browser = await chromium.launch({ headless: true, executablePath: EDGE });
  try {
    const page = await browser.newPage({ viewport: { width: 1500, height: 1200 } });
    await page.goto(`http://127.0.0.1:${port}`, { waitUntil: "networkidle", timeout: 60000 });
    await page.getByText("天基图像仿真工作台", { exact: false }).first().waitFor({ timeout: 60000 });
    await page.waitForTimeout(800);

    // Scene 1: image-plane (default). Confirm the 帧间隔 cadence widget label
    // is present (rendered inline in the image-plane block) -> scene is active.
    await page.getByText("帧间隔 / s", { exact: false }).first().waitFor({ timeout: 15000 });
    await shoot(page, path.join(outDir, "scene_image_plane.png"));

    // Switch to Scene 2: mission (SPICE) via the sidebar radio. Confirm the
    // [start, end] epoch PERIOD inputs appear -> scene switched.
    await page.getByText("任务星历文件仿真", { exact: false }).first().click();
    await page.waitForTimeout(1500);
    await page.getByText("起始历元", { exact: false }).first().waitFor({ timeout: 15000 });
    await page.getByText("结束历元", { exact: false }).first().waitFor({ timeout: 15000 });
    await shoot(page, path.join(outDir, "scene_mission_spice.png"));

    console.log("OK both scenes captured");
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err.message || err);
  process.exit(1);
});
