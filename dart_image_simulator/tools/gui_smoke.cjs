const { chromium } = require("playwright-core");
const fs = require("node:fs/promises");
const path = require("node:path");

async function main() {
  const port = process.argv[2] || "8513";
  const output = process.argv[3] || path.resolve("output/playwright/dart_sim_gui_desktop.png");
  const browser = await chromium.launch({
    headless: true,
    executablePath: "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe",
  });
  try {
    const page = await browser.newPage({ viewport: { width: 1440, height: 1000 } });
    await page.goto(`http://127.0.0.1:${port}`, {
      waitUntil: "networkidle",
      timeout: 60000,
    });
    await page.getByRole("heading", { name: "DART/DRACO 图像仿真工作台" }).waitFor();
    await page.getByRole("button", { name: "运行仿真" }).click();
    await page.waitForTimeout(7000);
    const exceptions = await page.locator('[data-testid="stException"]').count();
    if (exceptions) {
      throw new Error(`Streamlit rendered ${exceptions} exception block(s)`);
    }
    await fs.mkdir(path.dirname(output), { recursive: true });
    await page.screenshot({ path: output, fullPage: true });
    console.log(
      JSON.stringify({
        title: await page.title(),
        heading: await page.locator("h1").first().innerText(),
        runButton: await page.getByRole("button", { name: "运行仿真" }).count(),
        exceptions,
        output,
      })
    );
  } finally {
    await browser.close();
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
