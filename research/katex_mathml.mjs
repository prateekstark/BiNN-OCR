// Keeps running: reads one JSON array of LaTeX strings per line, answers with one JSON array of MathML strings ("" if KaTeX rejects it).
// Two formulas with the same MathML look the same. Usage: node katex_mathml.mjs KATEX_DIR
import { createInterface } from "node:readline";
import { createRequire } from "node:module";
import { join, resolve } from "node:path";
const katex = createRequire(import.meta.url)(join(resolve(process.argv[2]), "katex.min.js"));
const strip = s => s.replace(/<annotation[\s\S]*?<\/annotation>/g, "").replace(/<\/?(span|semantics|math)[^>]*>/g, "").replace(/[\s\u200a-\u200d\u2060\ufeff]+/g, "");
for await (const line of createInterface({ input: process.stdin })) {
  const out = JSON.parse(line).map(t => { try { return strip(katex.renderToString(t, { output: "mathml", displayMode: true, throwOnError: true, strict: false })); } catch { return ""; } });
  process.stdout.write(JSON.stringify(out) + "\n");
}
