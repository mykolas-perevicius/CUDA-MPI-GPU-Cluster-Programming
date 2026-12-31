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
    const client = engine === chromium ? await page.context().newCDPSession(page) : null;
    if (client) await client.send("Emulation.setCPUThrottlingRate", { rate: 4 });
    await page.goto(url);
    await page.waitForFunction(() => performance.getEntriesByName("sample-visible").length > 0);
    const first = await page.evaluate(() => {
      const canvas = document.querySelector("#picture"),
        rect = canvas.getBoundingClientRect();
      const rgba = canvas.getContext("2d").getImageData(0, 0, 227, 227).data;
      return {
        visible:
          rect.top >= 0 &&
          rect.bottom <= innerHeight &&
          rect.width > 50 &&
          rgba[3] === 255 &&
          rgba[0] !== rgba[4 * 227 * 120],
        ms: Math.max(
          performance.getEntriesByName("sample-visible")[0].startTime,
          performance.getEntriesByName("first-contentful-paint")[0]?.startTime || 0,
        ),
      };
    });
    assert.ok(first.visible);
    if (client) {
      console.log("4x CPU slowdown, sample painted by", first.ms, "ms");
      assert.ok(first.ms < 2000);
      await page.waitForFunction(() => performance.getEntriesByName("first-map").length > 0, null, {
        timeout: 60000,
      });
      console.log(
        "First computed map by",
        await page.evaluate(() => performance.getEntriesByName("first-map")[0].startTime),
        "ms",
      );
      await client.send("Emulation.setCPUThrottlingRate", { rate: 1 });
    }
    await done();
    assert.equal(await page.locator("#progress").evaluate((e) => e.value), 7);
    await checkFields(page);

    const text = (id) => page.locator("#" + id).textContent();
    const traffic = async () => parseInt((await text("bytes")).replaceAll(",", ""));
    const borders = await traffic();
    console.log(engine.name(), "borders", borders);
    assert.equal(borders, 355572);
    await checkScaling(page);
    assert.equal(await page.locator(".bar i").count(), 28);
    assert.equal(await page.locator(".lane").count(), 4);
    assert.equal(await page.locator(".layer canvas").count(), 8);
    await page.locator("#detail").tap();
    assert.match(await text("coordinates"), /67 × 67/);
    assert.equal(await page.locator("#path canvas").count(), 8);
    assert.equal(await page.locator("#path .travel").count(), 6);
    await page.locator("#detail").press("ArrowLeft");
    assert.match(await text("coordinates"), /Column 6 /);
    await page.locator("#move button").last().tap();
    await page.locator("#closeField").press("Enter");
    await page.emulateMedia({ reducedMotion: "reduce" });
    await page.locator("#slow").tap();
    assert.equal(await text("play"), "Play");
    assert.match(await text("flight"), /10,896 bytes/);
    assert.equal(await page.locator("#flight").evaluate((e) => e.getAnimations({ subtree: true }).length), 0);
    await page.locator("#next").press("Enter");
    assert.equal(await text("position"), "2 / 18");
    await page.locator("#closeReplay").tap();
    await page.emulateMedia({ reducedMotion: "no-preference" });
    await page.locator("#slow").tap();
    assert.equal(await text("play"), "Pause");
    assert.equal(await page.evaluate(() => records.reduce((sum, r) => sum + r.bytes, 0)), borders);
    if (process.env.SHOTS) {
      await page.locator("#replay").evaluate((e) => e.scrollIntoView({ block: "center" }));
      await page.waitForTimeout(800);
      await page.screenshot({ path: process.env.SHOTS + "/rows.png" });
    }
    await page.locator("#closeReplay").tap();
    if (process.env.SHOTS) {
      await page.setViewportSize({ width: 1360, height: 1050 });
      await page.locator("#detail").click();
      await page.screenshot({ path: process.env.SHOTS + "/trace.png", fullPage: true });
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
    await page.locator("#detail").tap();
    assert.ok((await page.locator("#path .bad").count()) > 0);
    await page.locator("#tour").tap();
    await page.locator("#advance").press("Enter");
    await page.keyboard.press("Escape");
    assert.ok(await page.locator("#guide").isHidden());
    await done();
    const samples = new Set();
    for (const filter of ["edges", "blur", "corners", "random"]) {
      await page.locator('[data-bank="' + filter + '"]').tap();
      await done();
      const sample = await page.evaluate(() => maps[6].slice(0, 12).join(","));
      samples.add(sample);
    }
    assert.equal(samples.size, 4);
    await page.emulateMedia({ reducedMotion: "reduce" });
    await walkTour(page, client, true);
    await page.emulateMedia({ reducedMotion: "no-preference" });
    await walkTour(page, client, false);
    if (client) {
      const start = Date.now();
      await page.locator("#tour").tap();
      for (const [i, sharing] of ["full", "full", "halo", "short", "halo"].entries()) {
        await page.waitForFunction((i) => current === i && ready, i, {
          timeout: 90000,
        });
        assert.equal(await page.evaluate(() => mode), sharing);
        assert.equal(await page.locator("#workers").inputValue(), i ? "4" : "1");
        assert.equal(await page.locator(".focus").count(), 1);
        if (i === 2) assert.ok(await page.locator("#replay").isVisible());
        if (i === 4) assert.ok(await page.locator("#field").isVisible());
      }
      await page.locator("#guide").waitFor({ state: "hidden" });
      console.log("Tour duration", (Date.now() - start) / 1000, "seconds");
    }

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
    assert.equal(await page.locator(".lane").count(), 16);

    async function compare(count, mode, gpu = false) {
      const result = await page.evaluate(
        async ({ count, mode, gpu }) => {
          const rand = random(42);
          const input = Float32Array.from({ length: 227 * 227 * 3 }, () => rand() * 0.1);
          const { output, times, sent, records } = await forward(input, count, mode, gpu);
          if (records.reduce((n, r) => n + r.bytes, 0) !== sent)
            throw Error("Transfer log and sent bytes disagree");
          if (
            mode === "halo" &&
            counts[count - 1].some((row, i) => {
              const events = records.filter((r) => r.layer === i);
              return row.messages !== events.length || events.reduce((n, r) => n + r.bytes, 0) !== row.bytes;
            })
          )
            throw Error("Model and recorded worker transfers disagree");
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
        if (delta !== 0) assert.fail("Mismatch at " + i + " absolute error " + delta);
        max = Math.max(max, delta);
      }
      console.log(engine.name(), gpu ? "WebGPU" : "CPU", mode, count, result.sent, "bytes, max error", max);
    }
    for (let count = 1; count <= 16; count++) {
      await compare(count, "halo");
      await compare(count, "full");
    }
    if (await page.locator("#gpu").isVisible()) {
      for (const count of [1, 2, 3, 4, 7, 16]) await compare(count, "halo", true);
    } else console.log(engine.name(), "WebGPU unavailable");
    assert.deepEqual(faults, []);
  } finally {
    await browser.close();
  }
}

// Independent spatial oracle. Enumerate every tap, with no rectangle or
// stride-inversion logic shared with the browser. ReLU and LRN keep x and y.
async function checkFields(page) {
  const actual = await page.evaluate(() =>
    Array.from({ length: 169 }, (_, i) => receptive(i % 13, Math.floor(i / 13))),
  );
  const sizes = [227, 55, 55, 27, 27, 27, 13, 13];
  const windows = [
    [11, 4, 0],
    [1, 1, 0],
    [3, 2, 0],
    [5, 1, 2],
    [1, 1, 0],
    [3, 2, 0],
    [1, 1, 0],
  ];
  for (let index = 0; index < 169; index++) {
    let pixels = new Set([index]);
    for (let i = 7; i >= 0; i--) {
      const { x, y, right, bottom } = actual[index][i],
        side = sizes[i];
      assert.equal((right - x) * (bottom - y), pixels.size);
      for (let row = y; row < bottom; row++)
        for (let col = x; col < right; col++)
          if (!pixels.has(row * side + col))
            assert.fail("Incorrect field at output " + index + " layer " + i);
      if (!i) break;
      const [width, stride, pad] = windows[i - 1],
        prev = sizes[i - 1],
        next = new Set();
      for (const pixel of pixels) {
        for (let r = 0; r < width; r++)
          for (let c = 0; c < width; c++) {
            const u = (pixel % side) * stride + c - pad,
              v = Math.floor(pixel / side) * stride + r - pad;
            if (u >= 0 && u < prev && v >= 0 && v < prev) next.add(v * prev + u);
          }
      }
      pixels = next;
    }
  }
  console.log("169 receptive fields × 8 stages match brute force");
}
// Independent oracle: enumerate every input row touched by each output
// window. Deduplicate only within a directed sender/receiver pair.
function enumerate(p) {
  const shapes = [
    [227, 3, 55, 96, 11, 4, 0],
    [55, 96, 55, 96, 1, 1, 0],
    [55, 96, 27, 96, 3, 2, 0],
    [27, 96, 27, 256, 5, 1, 2],
    [27, 256, 27, 256, 1, 1, 0],
    [27, 256, 13, 256, 3, 2, 0],
    [13, 256, 13, 256, 1, 1, 0],
  ];
  function owners(h) {
    const ids = [];
    for (let i = 0; i < p; i++) while (ids.length < Math.floor(((i + 1) * h) / p)) ids.push(i);
    return ids;
  }
  return shapes.map(([w, c, h, k, f, s, pad], i) => {
    const src = owners(w),
      dst = owners(h),
      transfers = new Map(),
      work = Array(p).fill(0);
    for (let y = 0; y < h; y++) {
      const to = dst[y];
      for (let r = y * s - pad; r < y * s - pad + f; r++) {
        if (r < 0 || r >= w || src[r] === to) continue;
        const pair = src[r] + "-" + to;
        if (!transfers.has(pair)) transfers.set(pair, new Set());
        transfers.get(pair).add(r);
      }
      for (let d = 0; d < k; d++) {
        const cost = [363, 1, 9, 2400, 1, 9, Math.min(k - 1, d + 2) - Math.max(0, d - 2) + 1][i];
        work[to] += h * cost;
      }
    }
    const bytes = [...transfers.values()].reduce((n, rs) => n + rs.size * w * c * 4, 0);
    return {
      bytes,
      messages: transfers.size,
      units: work.reduce((a, b) => a + b, 0),
      largest: Math.max(...work),
    };
  });
}

async function checkScaling(page) {
  const data = await page.evaluate(() =>
    counts.map((rows, i) => ({
      rows: rows.map(({ name, ...r }) => r),
      slow: estimate(i + 1, 1),
      fast: estimate(i + 1, 10000),
      fixed: amdahl(i + 1),
      scaled: gustafson(i + 1),
    })),
  );
  assert.equal(data.length, 16);
  for (const [index, { rows, slow, fast, fixed, scaled }] of data.entries()) {
    const p = index + 1;
    assert.deepEqual(rows, enumerate(p));
    for (const e of [slow, fast]) {
      assert.ok(e.compute > 0 && e.wait >= 0 && e.exchange >= 0);
      assert.equal(e.total, e.compute + e.wait + e.exchange);
      const critical = rows.reduce((sum, r) => sum + r.largest, 0) / 1e7;
      const transfer = rows.reduce((t, r) => t + r.bytes / (e === slow ? 1000 : 1e7) + r.messages * 0.02, 0);
      assert.ok(Math.abs(e.total - critical - transfer) < 1e-9);
    }
    if (p === 1) assert.equal(slow.total, slow.compute);
    else {
      assert.ok(slow.total > data[0].slow.total);
      assert.ok(fast.total < data[0].fast.total);
    }
    assert.ok(Math.abs(fixed - p / (0.1 * p + 0.9)) < 1e-10);
    assert.ok(Math.abs(scaled - (0.1 + 0.9 * p)) < 1e-10);
  }
  const measured = await page.locator("#timing").innerText();
  const clock = await page.locator("#history").innerText();
  const file = "../../final_project/logs/summary_fullsuite_20250509_124616.csv";
  const source = readFileSync(file, "utf8")
    .split("\n")
    .filter((line) => line.includes("V2 2.1-broadcast-all"));
  assert.equal(source.length, 2);
  for (const row of source) {
    const [, ms] = row.match(/✔,"✔",([\d.]+),"13x13x256"/);
    assert.ok(clock.includes(ms + " ms"));
  }
  assert.ok(clock.includes(file.slice(6)) && !clock.includes("V4"));
  assert.ok(!clock.includes("610.17") && !clock.includes("898.987"));
  const records = source.map((row) => row.split('"').at(-2));
  assert.equal(records[0], records[1]);
  await page.locator("nav a").tap();
  await page.locator("#parallel").press("End");
  assert.match(await page.locator("#basis").innerText(), /3 of 16/);
  await page.locator("#linkSpeed").press("Home");
  assert.match(await page.locator("#finding").innerText(), /slower/);
  await page.locator("#linkSpeed").press("End");
  assert.match(await page.locator("#finding").innerText(), /faster/);
  await page.locator("#parallel").press("Home");
  assert.match(await page.locator("#finding").innerText(), /No borders/);
  assert.equal(await page.locator("#timing").innerText(), measured);
  assert.equal(await page.locator("#history").innerText(), clock);
  await page.locator("#model summary").tap();
  assert.ok(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
  await page.locator("#model summary").tap();
  assert.ok(
    await page.evaluate(() => {
      const adds = (el) => {
        const numbers = Array.from(el.querySelectorAll("b"), (b) =>
          Math.round(parseFloat(b.textContent) * 100),
        );
        return numbers.length === 4 && numbers[0] + numbers[1] + numbers[2] === numbers[3];
      };
      if (!adds($("observed"))) return false;
      for (const rate of [0, 100, 200, 300, 400])
        for (let i = 1; i <= 16; i++) {
          $("parallel").value = i;
          $("linkSpeed").value = rate;
          model();
          if (!adds($("sum"))) return false;
        }
      return true;
    }),
  );
  console.log("All 16 partitions match the independent cost and row oracle");
}

async function walkTour(page, client, touch) {
  const key = (key) => page.keyboard.press(key);
  const click = (id) => page.locator("#" + id).tap();
  if (touch) await click("tour");
  else {
    await page.locator("#tour").focus();
    await key("Enter");
  }
  await page.waitForFunction(() => document.activeElement.id === "pause");
  if (touch) await click("pause");
  else {
    await key("Space");
    await key("Shift+Tab");
    assert.equal(await page.evaluate(() => document.activeElement.id), "advance");
    await key("Tab");
    assert.equal(await page.evaluate(() => document.activeElement.id), "pause");
    await key("Tab");
    await key("Tab");
  }
  const dialog = page.getByRole("dialog", { name: "Guided tour" });
  for (const [i, expected] of [
    /0 bytes sent/,
    /8,419,140 bytes/,
    /355,572 bytes/,
    /rows differ/,
    /67 × 67/,
  ].entries()) {
    await page.waitForFunction((i) => current === i && ready, i, { timeout: 120000 });
    const tree = await dialog.ariaSnapshot();
    assert.match(tree, expected);
    assert.match(tree, /Resume/);
    assert.match(tree, /Exit tour/);
    assert.match(tree, i === 4 ? /Finish/ : /Next/);
    if (client) {
      const nodes = (await client.send("Accessibility.getFullAXTree")).nodes.filter((n) => !n.ignored);
      assert.ok(nodes.some((n) => n.role.value === "dialog" && n.name.value === "Guided tour"));
      assert.ok(nodes.some((n) => n.role.value === "StaticText" && expected.test(n.name?.value)));
      assert.equal(nodes.filter((n) => n.role.value === "button").length, 3);
    }
    await page.waitForFunction(
      () => {
        const target = document.querySelector(".focus").getBoundingClientRect();
        const overlay = document.querySelector("#guide").getBoundingClientRect();
        return (
          target.top >= 0 &&
          target.bottom <= overlay.top &&
          overlay.bottom <= innerHeight &&
          document.documentElement.scrollWidth <= 402
        );
      },
      null,
      { timeout: 5000 },
    );
    if (touch) await click("advance");
    else {
      assert.equal(await page.evaluate(() => document.activeElement.id), "advance");
      await key("Enter");
    }
  }
  assert.ok(await dialog.isHidden());
  assert.equal(await page.evaluate(() => document.activeElement.id), "tour");
  console.log(touch ? "Touch" : "Keyboard", "tour and accessibility tree passed at 402 × 874");
}
