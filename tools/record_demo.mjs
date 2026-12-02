// Records the demo GIF (docs/demo.gif) of the chat page in real time.
//
//   inkling serve --port 8091 --ctx 32768 &
//   node tools/record_demo.mjs http://127.0.0.1:8091/ /tmp/demo "Explain how a refrigerator keeps food cold, in one short paragraph."
//   ffmpeg -framerate 15 -i /tmp/demo/seq/%05d.png \
//     -vf "scale=800:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128:stats_mode=diff[p];[b][p]paletteuse=dither=bayer:bayer_scale=5:diff_mode=rectangle" \
//     -loop 0 docs/demo.gif
//
// A headless Chrome with an empty temporary profile loads the page; the DevTools screencast sends a frame on
// every change, and each frame is stamped with the time it arrived. The frames are then resampled at 15 fps
// against those times (seq/), so the GIF plays at the real speed. Needs Node 22+ (built-in WebSocket) and
// Google Chrome; the "Thinking" fold is opened as soon as it appears, so the reasoning is seen streaming.
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, writeFileSync, rmSync, symlinkSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [url, out, prompt] = process.argv.slice(2);
if (!prompt) { console.error("usage: node tools/record_demo.mjs <page-url> <out-dir> <prompt>"); process.exit(2); }
const W = 960, H = 600, PORT = 9333;
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
mkdirSync(join(out, "frames"), { recursive: true });
const profile = mkdtempSync(join(tmpdir(), "demo-chrome-"));

const chrome = spawn("/Applications/Google Chrome.app/Contents/MacOS/Google Chrome", [
  "--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  `--window-size=${W},${H}`, "--hide-scrollbars", "--no-first-run", "--no-default-browser-check",
  "--force-color-profile=srgb", "about:blank",
], { stdio: "ignore" });

let target;
for (let i = 0; i < 50 && !target; i++) {
  await sleep(200);
  try {
    const list = await (await fetch(`http://127.0.0.1:${PORT}/json/list`)).json();
    target = list.find((t) => t.type === "page");
  } catch {}
}
if (!target) throw new Error("chrome did not start");

const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise((r) => ws.addEventListener("open", r, { once: true }));
let nextId = 1;
const pending = new Map();
const frames = [];
ws.addEventListener("message", (ev) => {
  const msg = JSON.parse(ev.data);
  if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); return; }
  if (msg.method === "Page.screencastFrame") {
    const { data, sessionId } = msg.params;
    const file = join(out, "frames", String(frames.length).padStart(5, "0") + ".png");
    writeFileSync(file, Buffer.from(data, "base64"));
    frames.push({ file, t: performance.now() / 1000 });
    send("Page.screencastFrameAck", { sessionId });
  }
});
function send(method, params = {}) {
  const id = nextId++;
  ws.send(JSON.stringify({ id, method, params }));
  return new Promise((r) => pending.set(id, r));
}
const evaluate = async (expression) =>
  (await send("Runtime.evaluate", { expression, returnByValue: true })).result?.result?.value;

await send("Page.enable");
await send("Runtime.enable");
await send("Emulation.setDeviceMetricsOverride", { width: W, height: H, deviceScaleFactor: 1, mobile: false });
await send("Page.navigate", { url });
await sleep(1500);
// Open the "Thinking" fold as soon as it appears, so the reasoning is seen streaming too.
await evaluate(`new MutationObserver(() => document.querySelectorAll("details:not([open])").forEach((d) => d.open = true))
  .observe(document.body, { subtree: true, childList: true }); true`);

await send("Page.startScreencast", { format: "png", everyNthFrame: 1, maxWidth: W, maxHeight: H });
await sleep(1200);
await evaluate(`document.getElementById("input").focus(); true`);
for (const ch of prompt) { await send("Input.insertText", { text: ch }); await sleep(28); }
await sleep(700);
const enter = { key: "Enter", code: "Enter", windowsVirtualKeyCode: 13, nativeVirtualKeyCode: 13 };
await send("Input.dispatchKeyEvent", { type: "keyDown", ...enter, text: "\r" });
await send("Input.dispatchKeyEvent", { type: "keyUp", ...enter });

const started = Date.now();
let status = "";
while (Date.now() - started < 120000) {
  await sleep(200);
  status = await evaluate(`document.getElementById("status").textContent`);
  if (/generated/.test(status)) break;
}
await sleep(3000);
await send("Page.stopScreencast");
const end = performance.now() / 1000;
ws.close();
chrome.kill();
await sleep(300);
rmSync(profile, { recursive: true, force: true });

// Resample at 15 fps against the arrival times: seq/NNNNN.png links to the frame on screen at that moment.
const fps = 15;
mkdirSync(join(out, "seq"), { recursive: true });
for (let k = 0, j = 0; k < Math.floor((end - frames[0].t) * fps); k++) {
  const now = frames[0].t + k / fps;
  while (j + 1 < frames.length && frames[j + 1].t <= now) j++;
  symlinkSync(frames[j].file, join(out, "seq", String(k).padStart(5, "0") + ".png"));
}
console.log(`${frames.length} frames over ${(end - frames[0].t).toFixed(1)} s; status: ${status}`);
