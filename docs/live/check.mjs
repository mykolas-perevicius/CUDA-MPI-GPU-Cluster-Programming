// Run from docs/live with Node 22+, g++ and Playwright installed.
import assert from "node:assert/strict";
import { execFileSync } from "node:child_process";
import { readFileSync, mkdtempSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { chromium, firefox, webkit } from "playwright";

const tmp = mkdtempSync(join(tmpdir(), "alexnet-"));
const v1 = "../../final_project/v1_serial";
execFileSync("g++", [
  "-std=c++17",
  "-O2",
  "-ffp-contract=off",
  "-I" + v1 + "/include",
  "reference.cpp",
  v1 + "/src/alexnet_serial.cpp",
  v1 + "/src/layers_serial.cpp",
  "-o",
  tmp + "/v1",
]);
execFileSync(tmp + "/v1", [tmp + "/output"]);
const bytes = readFileSync(tmp + "/output");
assert.equal(bytes.length, 13 * 13 * 256 * 4);
const reference = new Float32Array(bytes.buffer, bytes.byteOffset, bytes.length / 4);

for (const engine of [chromium, webkit, firefox]) {
  if (process.argv[2] && process.argv[2] !== engine.name()) continue;
  const browser = await engine.launch(
    engine === chromium ? { args: ["--enable-unsafe-webgpu", "--use-angle=swiftshader"] } : {},
  );
  try {
    const page = await browser.newPage({ viewport: { width: 402, height: 874 }, hasTouch: true });
    const faults = [];
    page.on("pageerror", (e) => faults.push(e.message));
    page.on("console", (m) => {
      if (m.type() === "error") console.log(m.text());
    });
    const url = "http://localhost:8080/";
    await page.route(/^https?:/, (route) => {
      if (route.request().url() === url)
        return route.fulfill({ path: "index.html", contentType: "text/html" });
      faults.push(route.request().url());
      return route.abort();
    });
    const done = async () => {
      await page.waitForFunction(() => !document.querySelector("#controls").disabled, null, {
        timeout: 120000,
      });
      assert.match(await page.locator("#status").textContent(), /Complete/);
      assert.equal(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth), true);
      assert.deepEqual(faults, []);
    };
    await page.goto(url);
    await done();
    const text = (id) => page.locator("#" + id).textContent();
    const traffic = async () => parseInt((await text("bytes")).replaceAll(",", ""));
    const borders = await traffic();
    console.log(engine.name(), "borders", borders);
    assert.equal(borders, 355572);
    assert.equal(await page.locator("#compare span").count(), 3);
    assert.equal(await page.locator(".bar i").count(), 28);
    assert.equal(await page.locator(".lane").count(), 4);
    assert.equal(await page.locator(".layer canvas").count(), 8);
    if (process.env.SHOTS) {
      await page.setViewportSize({ width: 1360, height: 1000 });
      await page.screenshot({ path: process.env.SHOTS + "/desktop.png", fullPage: true });
      await page.setViewportSize({ width: 402, height: 874 });
    }
    await page.locator("[data-mode=short]").tap();
    await done();
    assert.equal(await traffic(), 130716);
    assert.match(await text("verdict"), /of 13 output rows differ/);
    assert.ok(
      await page.evaluate(
        () =>
          wrong.length > 0 &&
          wrong.every((y) => {
            const [r, g] = document.querySelector("#detail").getContext("2d").getImageData(0, y, 1, 1).data;
            return r > g + 60;
          }),
      ),
    );
    if (process.env.SHOTS) await page.screenshot({ path: process.env.SHOTS + "/mobile.png", fullPage: true });
    await page.locator("[data-mode=full]").press("Enter");
    await done();
    assert.equal(await traffic(), 8419140);
    await page.locator("#workers").press("Home");
    await done();
    assert.equal(await traffic(), 0);
    await page.locator(".layer").nth(1).press("Enter");
    await page.locator("#channel").press("End");
    assert.equal(await text("index"), "96 / 96");
    const original = await page.locator("#picture").evaluate((c) => c.toDataURL());
    const image = await page.locator("#detail").screenshot();
    await page.locator("#file").setInputFiles({ name: "sample.png", mimeType: "image/png", buffer: image });
    await page.waitForFunction(() => document.querySelector("#controls").disabled);
    await done();
    assert.deepEqual(faults, []);

    assert.notEqual(await page.locator("#picture").evaluate((c) => c.toDataURL()), original);
    await page.locator("#workers").press("End");
    await done();
    assert.equal(await page.locator(".lane").count(), 8);

    async function compare(count, mode, gpu = false) {
      const result = await page.evaluate(
        async ({ count, mode, gpu }) => {
          const rand = random(42);
          const input = Float32Array.from({ length: 227 * 227 * 3 }, () => rand() * 0.1);
          const { output, times, sent } = await forward(input, count, mode, gpu);
          return { values: Array.from(output), times, sent, expected: payload(count, mode) };
        },
        { count, mode, gpu },
      );
      assert.equal(result.times.length, count);
      assert.equal(result.sent, result.expected);
      assert.equal(result.values.length, reference.length);
      let max = 0;
      for (const [i, x] of result.values.entries()) {
        const delta = Math.abs(reference[i] - x);
        if (!(delta <= 1e-5)) assert.fail("Mismatch at " + i + " absolute error " + delta);
        max = Math.max(max, delta);
      }
      console.log(engine.name(), gpu ? "WebGPU" : "CPU", mode, count, result.sent, "bytes, max error", max);
    }
    for (const count of [1, 2, 3, 4, 7]) {
      await compare(count, "halo");
      await compare(count, "full");
    }
    if (await page.locator("#gpu").isVisible()) {
      for (const count of [1, 2, 3, 4, 7]) await compare(count, "halo", true);
    } else console.log(engine.name(), "WebGPU unavailable");
    assert.deepEqual(faults, []);
  } finally {
    await browser.close();
  }
}
