const { chromium } = require("playwright-core");
const fs = require("node:fs/promises");
const path = require("node:path");

async function inspectPage(page, port, output, viewport) {
  await page.setViewportSize(viewport);
  await page.waitForTimeout(500);
  await page.getByRole("heading", { name: "DART/DRACO 图像仿真工作台" }).scrollIntoViewIfNeeded();
  await page.getByRole("heading", { name: "DART/DRACO 图像仿真工作台" }).waitFor();
  const exceptions = await page.locator('[data-testid="stException"]').count();
  const rawTabs = await page.getByRole("tab", { name: "真实 RAW" }).count();
  const overflow = await page.evaluate(
    () => document.documentElement.scrollWidth > document.documentElement.clientWidth + 1,
  );
  if (exceptions) {
    throw new Error(`Streamlit rendered ${exceptions} exception block(s)`);
  }
  if (!rawTabs) {
    throw new Error("DART task did not expose the real RAW tab");
  }
  if (overflow) {
    throw new Error(`horizontal overflow at ${viewport.width}px`);
  }
  await fs.mkdir(path.dirname(output), { recursive: true });
  await page.screenshot({ path: output, fullPage: true });
  const stat = await fs.stat(output);
  if (stat.size < 20000) {
    throw new Error(`screenshot is unexpectedly small: ${stat.size} bytes`);
  }
  const resultHeading = page.getByRole("heading", { name: "图像与真值" });
  await resultHeading.scrollIntoViewIfNeeded();
  await page.waitForTimeout(500);
  const resultOutput = output.replace(/\.png$/i, "_result.png");
  await page.screenshot({ path: resultOutput });
  const resultStat = await fs.stat(resultOutput);
  const renderedImages = await page.locator("img").evaluateAll(
    (images) => images.filter((image) => image.naturalWidth > 16 && image.naturalHeight > 16).length,
  );
  if (!renderedImages || resultStat.size < 20000) {
    throw new Error("scientific result image did not render");
  }
  return {
    output,
    bytes: stat.size,
    resultOutput,
    resultBytes: resultStat.size,
    renderedImages,
    exceptions,
    rawTabs,
    overflow,
  };
}

async function main() {
  const port = process.argv[2] || "8517";
  const outputDir = process.argv[3] || path.resolve("output/dart_sim_gui");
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
    await page.getByRole("button", { name: "运行仿真" }).click();
    await page.waitForTimeout(8000);
    await page.getByRole("heading", { name: "图像与真值" }).scrollIntoViewIfNeeded();
    await page.locator("img").first().waitFor({ timeout: 30000 });

    const desktop = await inspectPage(
      page,
      port,
      path.join(outputDir, "desktop.png"),
      { width: 1440, height: 1000 },
    );
    const mobile = await inspectPage(
      page,
      port,
      path.join(outputDir, "mobile.png"),
      { width: 390, height: 844 },
    );
    console.log(JSON.stringify({ desktop, mobile }));
  } finally {
    await browser.close();
  }
}

main().catch((error) => {
  console.error(error);
  process.exitCode = 1;
});
