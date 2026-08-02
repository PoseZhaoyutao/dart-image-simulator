// Capture a fresh screenshot of the redesigned Streamlit workbench.
// Usage: node tools/capture_gui.cjs <port> <outputPng>
const { chromium } = require("playwright-core");
const fs = require("node:fs/promises");
const path = require("node:path");

const EDGE = "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";

async function main() {
  const port = process.argv[2] || "8531";
  const output = path.resolve(process.argv[3] || "docs/figures/gui_workbench.png");
  const browser = await chromium.launch({ headless: true, executablePath: EDGE });
  try {
    const page = await browser.newPage({ viewport: { width: 1500, height: 1080 } });
    await page.goto(`http://127.0.0.1:${port}`, { waitUntil: "networkidle", timeout: 60000 });
    // Current workbench title.
    await page.getByText("天基图像仿真工作台", { exact: false }).first().waitFor({ timeout: 60000 });
    // Run the default scene so the result panel is populated.
    await page.getByRole("button", { name: "运行仿真" }).click();
    await page.waitForTimeout(7000);
    await page.getByRole("heading", { name: "图像与真值" }).scrollIntoViewIfNeeded();
    await page.locator("img").first().waitFor({ timeout: 30000 });
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.waitForTimeout(500);
    const exceptions = await page.locator('[data-testid="stException"]').count();
    if (exceptions) throw new Error(`Streamlit rendered ${exceptions} exception block(s)`);
    await fs.mkdir(path.dirname(output), { recursive: true });
    await page.screenshot({ path: output, fullPage: true });
    const stat = await fs.stat(output);
    if (stat.size < 20000) throw new Error(`screenshot too small: ${stat.size} bytes`);
    console.log(`captured ${output} (${stat.size} bytes), exceptions=${exceptions}`);
  } finally {
    await browser.close();
  }
}

main().catch((err) => {
  console.error(err.message || err);
  process.exit(1);
});
