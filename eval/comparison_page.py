"""One HTML page that compares a finished run with OCRia-nano-1: scores of all pages, and one page per category side by side.

The example pages are drawn at random with a fixed seed from the development split, never chosen, and every one shows how many of its
tests each system passes. The page holds pictures and text of benchmark documents: keep it local unless their licences are cleared.

    python eval/comparison_page.py --tag release-2026-12-26 --out comparison.html [--seed 1] [--per-category 1]
"""
import argparse, base64, collections, html, json, os, random, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "official"))
import score  # noqa: E402

LIMIT = 20000  # characters of one output

STYLE = """
:root{color-scheme:light dark;--bg:#fbfaf7;--ink:#1f2328;--soft:#5d6470;--line:#d9d6cd;--card:#fff;--a:#0b6e4f;--b:#a65a00}
@media(prefers-color-scheme:dark){:root{--bg:#16181c;--ink:#e6e4de;--soft:#a2a8b3;--line:#33373e;--card:#1e2126;--a:#4cc79b;--b:#e0a058}}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);font:16px/1.55 system-ui,sans-serif}
main{max-width:1400px;margin:0 auto;padding:32px 20px 80px}h1{font-size:1.9rem;margin:0 0 .3em}h2{margin:2.2em 0 .5em;font-size:1.25rem}
p{max-width:75ch}.soft{color:var(--soft)}table{border-collapse:collapse;font-variant-numeric:tabular-nums}
td,th{padding:6px 14px;border-bottom:1px solid var(--line);text-align:right}td:first-child,th:first-child{text-align:left}
.win{font-weight:700}.bar{display:block;height:6px;border-radius:3px;margin-top:3px}.a{background:var(--a)}.b{background:var(--b)}
.trio{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:14px}@media(max-width:900px){.trio{grid-template-columns:1fr}}
.trio>div{background:var(--card);border:1px solid var(--line);border-radius:8px;padding:12px;min-width:0}
.trio img{width:100%;height:auto;display:block}pre{white-space:pre-wrap;overflow-wrap:anywhere;font:12.5px/1.45 ui-monospace,monospace;margin:.5em 0 0;max-height:640px;overflow:auto}
.scroll{overflow-x:auto}
.out{margin-top:.5em;max-height:900px;overflow:auto;font-size:14px;overflow-wrap:anywhere}.out h1,.out h2,.out h3,.out h4,.out h5,.out h6{margin:.8em 0 .3em;font-size:1.1em}.out h1{font-size:1.3em}
.out p{margin:.5em 0;max-width:none}.out ul,.out ol{margin:.4em 0;padding-left:1.4em}.out table{margin:.6em 0;font-size:12.5px;overflow-wrap:normal}.out td,.out th{border:1px solid var(--line);padding:3px 7px;text-align:left;vertical-align:top}
.out math[display=block]{margin:.6em 0;overflow-x:auto}.bad{color:var(--b);font-family:ui-monospace,monospace;font-size:12px}
.switch{position:sticky;top:0;z-index:1;background:var(--bg);padding:8px 0}.switch button{font:inherit;color:var(--ink);background:var(--card);border:1px solid var(--line);border-radius:6px;padding:4px 12px;cursor:pointer}
.switch button[aria-pressed=true]{border-color:var(--a);color:var(--a);font-weight:700}body.source .out{display:none}body:not(.source) .trio pre{display:none}
"""

# Shows Markdown as a reader sees it. Only a few harmless tags of the output are kept, everything else is text.
SCRIPT = r"""
function show(md){
  const math=[],esc=t=>t.replace(/&/g,"&amp;").replace(/</g,"&lt;").replace(/>/g,"&gt;");
  const keep=(tex,display)=>{let h;try{h=katex.renderToString(tex,{displayMode:display,output:"mathml",throwOnError:true,trust:false})}catch(e){h='<span class="bad" title="this formula cannot be set">'+esc(tex)+"</span>"}math.push(h);return "\u0001"+(math.length-1)+"\u0002"};
  md=md.replace(/\\\$/g,"\u0003").replace(/\$\$([\s\S]+?)\$\$/g,(_,t)=>keep(t,true)).replace(/\$([^$\n]+?)\$/g,(_,t)=>keep(t,false));
  md=esc(md).replace(/&lt;(\/?)(sub|sup|u|b|i|s|del|em|strong|br|table|thead|tbody|tr|td|th)((?:\s+(?:colspan|rowspan)="?\d+"?)*)\s*\/?&gt;/gi,"<$1$2$3>");
  const line=t=>t.replace(/!\[[^\]]*\]\([^)]*\)/g,"[picture]").replace(/\*\*\*([^*\n]+)\*\*\*/g,"<b><i>$1</i></b>").replace(/\*\*([^*\n]+)\*\*/g,"<b>$1</b>").replace(/(^|[^\\*])\*([^*\s][^*\n]*)\*/g,"$1<i>$2</i>").replace(/~~([^~\n]+)~~/g,"<s>$1</s>").replace(/\\([*_#|\[\]~`>+-])/g,"$1");
  let h="",list="",par=[];
  const end=()=>{if(par.length)h+="<p>"+line(par.join("\n"))+"</p>";par=[]},close=()=>{end();if(list)h+="</"+list+">";list=""};
  const L=md.split("\n");
  for(let i=0;i<L.length;i++){
    const t=L[i].trim();let m;
    if(!t){end();continue}
    if(/^<table/i.test(t)){close();let b=L[i];while(!/<\/table>/i.test(b)&&i+1<L.length)b+="\n"+L[++i];h+=line(b);continue}
    if(t[0]=="|"&&i+1<L.length&&/^\|?[\s:|-]+$/.test(L[i+1].trim())&&L[i+1].includes("-")){close();
      const cells=r=>r.trim().replace(/^\||\|$/g,"").split(/(?<!\\)\|/).map(c=>line(c.trim())),row=(r,k)=>"<tr>"+cells(r).map(c=>"<"+k+">"+c+"</"+k+">").join("")+"</tr>";
      h+="<table>"+row(t,"th");i++;while(i+1<L.length&&L[i+1].trim()[0]=="|")h+=row(L[++i],"td");h+="</table>";continue}
    if(m=t.match(/^(#{1,6}) (.*)/)){close();h+="<h"+m[1].length+">"+line(m[2])+"</h"+m[1].length+">";continue}
    if(/^(-{3,}|\*{3,})$/.test(t)){close();h+="<hr>";continue}
    if(m=t.match(/^([-*\u2022]|\d+[.)]) (.*)/)){const k=/\d/.test(m[1])?"ol":"ul";end();if(list!=k){close();h+=k=="ol"?'<ol start="'+parseInt(m[1])+'">':"<ul>";list=k}h+="<li>"+line(m[2])+"</li>";continue}
    if(list)close();par.push(t)}
  close();return h.replace(/\u0001(\d+)\u0002/g,(_,n)=>math[n]).replace(/\u0003/g,"$");
}
document.querySelectorAll(".trio pre").forEach(p=>{const d=document.createElement("div");d.className="out";d.innerHTML=show(p.textContent);p.after(d)});
document.querySelectorAll(".switch button").forEach(b=>b.onclick=()=>{document.body.classList.toggle("source",b.dataset.view=="source");document.querySelectorAll(".switch button").forEach(o=>o.setAttribute("aria-pressed",o==b))});
"""


def picture(pdf):
    r = subprocess.run(["pdftoppm", "-jpeg", "-jpegopt", "quality=70", "-r", "80", "-singlefile", pdf], capture_output=True, check=True)
    return "data:image/jpeg;base64," + base64.b64encode(r.stdout).decode()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--per-category", type=int, default=1)
    ap.add_argument("--name", default="BiNN-OCR")
    ap.add_argument("--note", default="", help="a sentence about the run, for example that only the development split was scored")
    a = ap.parse_args()
    ours, theirs = os.path.join(score.S, "out", a.tag), os.path.join(score.S, "cache", "ocria_markdown")
    r = json.load(open(os.path.join(ours, "score_all.json")))
    tests = score.load_tests(list(score.CATS))
    held = score.heldout_pdfs(tests)
    passed = collections.defaultdict(lambda: [0, 0, 0])
    for t in r["tests"]:
        q = passed[t["pdf"]]
        q[0] += t["new"]
        q[1] += t["ocria"]
        q[2] += 1
    rows = ""
    for c, v in list(r["cats"].items()) + [("Overall (mean of the categories)", dict(tests=len(r["tests"]), new=r["overall"]["new"], ocria=r["overall"]["ocria"]))]:
        n, o = v["new"], v["ocria"]
        rows += (f"<tr><td>{html.escape(c)}</td><td>{v['tests']:,}</td>"
                 f"<td class='{'win' if n > o else ''}'>{n:.1f}<span class='bar a' style='width:{n:.0f}px'></span></td>"
                 f"<td class='{'win' if o > n else ''}'>{o:.1f}<span class='bar b' style='width:{o:.0f}px'></span></td></tr>")
    rng, blocks = random.Random(a.seed), ""
    for c in score.CATS:
        pages = sorted({t["pdf"] for t in tests if t["cat"] == c and t["pdf"] not in held and t["pdf"] in passed})
        for pdf in rng.sample(pages, min(a.per_category, len(pages))):
            n, o, all_ = passed[pdf]
            cells = ""
            for name, folder, k in ((a.name, ours, n), ("OCRia-nano-1", theirs, o)):
                text = score.read_md(folder, pdf) or ""
                cut = f"\n[... {len(text) - LIMIT:,} more characters]" if len(text) > LIMIT else ""
                cells += f"<div><b>{html.escape(name)}</b> <span class='soft'>{k} of {all_} tests passed</span><pre>{html.escape(text[:LIMIT] + cut) or '(empty)'}</pre></div>"
            blocks += (f"<h2>{html.escape(c)}</h2><p class='soft'>{html.escape(pdf)}</p><div class='trio'>"
                       f"<div><b>Page</b><img alt='Page of the document {html.escape(pdf)}' src='{picture(os.path.join(score.S, 'cache', 'pdfs', pdf))}'></div>{cells}</div>")
    katex = open(os.path.join(score.S, "katex", "katex.min.js"), encoding="utf-8").read().replace("</script", "<\\/script")
    text = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(a.name)} and OCRia-nano-1</title><style>{STYLE}</style></head><body><main>
<h1>{html.escape(a.name)} and OCRia-nano-1 on the same pages</h1>
<p>olmOCR-bench, {r['pdfs']:,} documents, {len(r['tests']):,} tests, run <code>{html.escape(a.tag)}</code>. Numbers are per cent of tests passed, scored for both systems by the same program,
<code>eval/official/score.py</code>. The higher value of a row is bold. {html.escape(a.note)}</p>
<div class="scroll"><table><tr><th>Category</th><th>Tests</th><th>{html.escape(a.name)}</th><th>OCRia-nano-1</th></tr>{rows}</table></div>
<p class="soft">Below: pages drawn at random, {a.per_category} per category (seed {a.seed}), from those that were open during development. They are samples, not proof; the table counts.</p>
<div class="switch"><button data-view="rendered" aria-pressed="true">Rendered</button> <button data-view="source" aria-pressed="false">Markdown source</button></div>
{blocks}</main><script>{katex}</script><script>{SCRIPT}</script></body></html>"""
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text)
    print(a.out, f"{len(text) / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
