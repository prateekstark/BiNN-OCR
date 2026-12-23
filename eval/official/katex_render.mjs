// Renders LaTeX strings with KaTeX in headless Chrome over CDP (no npm dependencies, Node >= 22).
// Usage: node katex_render.mjs KATEX_DIR IN.json OUT.jsonl   (IN: JSON array of strings)
// Page setup and span extraction follow olmocr/bench/katex/render.py.
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, writeFileSync, appendFileSync, existsSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";

const [dir, inp, out] = process.argv.slice(2);
const eqs = JSON.parse(readFileSync(inp, "utf8"));
const prof = mkdtempSync(join(tmpdir(), "katex-chrome-"));
const chrome = spawn(process.env.CHROME || "google-chrome",
  ["--headless=new", "--remote-debugging-port=0", `--user-data-dir=${prof}`, "--no-first-run",
   "--disable-gpu", "--disable-extensions", "--window-size=800,400", "about:blank"], { stdio: "ignore" });
const portFile = join(prof, "DevToolsActivePort");
for (let i = 0; i < 200 && !existsSync(portFile); i++) await new Promise(r => setTimeout(r, 100));
await new Promise(r => setTimeout(r, 200));
const port = readFileSync(portFile, "utf8").split("\n")[0];
const target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === "page");
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise(r => (ws.onopen = r));
let id = 0; const pend = new Map();
ws.onmessage = m => { const d = JSON.parse(m.data); if (pend.has(d.id)) { pend.get(d.id)(d); pend.delete(d.id); } };
const call = (method, params = {}) => new Promise(r => { pend.set(++id, r); ws.send(JSON.stringify({ id, method, params })); });
const ev = async expression => {
  const r = await call("Runtime.evaluate", { expression, returnByValue: true, awaitPromise: true });
  if (r.error || r.result.exceptionDetails) throw new Error(JSON.stringify(r.error || r.result.exceptionDetails).slice(0, 800));
  return r.result.result.value;
};
await call("Emulation.setDeviceMetricsOverride", { width: 800, height: 400, deviceScaleFactor: 1, mobile: false });
const css = readFileSync(join(dir, "katex.min.css"), "utf8"), js = readFileSync(join(dir, "katex.min.js"), "utf8");
await ev(`document.open();document.write('<!DOCTYPE html><html><head></head><body><div id="c"></div></body></html>');document.close();
const s=document.createElement('style');s.textContent=${JSON.stringify(`body{display:flex;justify-content:center;align-items:center;height:100vh;margin:0;background-color:white;color:black}#c{padding:0;font-size:24px}\n` + css)};document.head.append(s);1`);
await ev(js + ";1");
await ev(`window.go=eq=>{const c=document.getElementById('c');c.innerHTML='';
 try{katex.render(eq,c,{displayMode:true,throwOnError:true});}catch(e){return {eq,error:String(e.message)};}
 const m=c.querySelector('.katex-mathml math');
 const spans=[...c.querySelectorAll('span')].filter(s=>s.children.length===0&&/\\S/.test(s.textContent)).map(s=>{const r=s.getBoundingClientRect();return [s.textContent.trim(),r.x,r.y,r.width,r.height];});
 return {eq,mathml:m?m.outerHTML:'',spans};};1`);
writeFileSync(out, "");
for (let i = 0; i < eqs.length; i += 100) {
  const rs = await ev(`${JSON.stringify(eqs.slice(i, i + 100))}.map(go)`);
  appendFileSync(out, rs.map(r => JSON.stringify(r)).join("\n") + "\n");
}
ws.close(); chrome.kill();
await new Promise(r => { chrome.on("exit", r); setTimeout(r, 3000); });
try { rmSync(prof, { recursive: true, force: true }); } catch {}
process.exit(0);
