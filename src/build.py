#!/usr/bin/env python3
"""Build the study-plan site (single index.html) from the markdown sources."""
import html, json, re, sys, collections
from pathlib import Path
from markdown_it import MarkdownIt

SRC = Path(__file__).parent
OUT = Path(sys.argv[1]) if len(sys.argv) > 1 else SRC.parent
OUT.mkdir(parents=True, exist_ok=True)

md = MarkdownIt("commonmark", {"html": True}).enable("table")

# ---------- article titles ----------
T = {}
for line in open(SRC / "data" / "ids.txt", encoding="utf-8"):
    p = line.rstrip("\n").split("|")
    title = p[3] if len(p) > 3 and p[2] == "M" else p[2]
    T[p[0]] = html.unescape(title)
T["10563"] = "Adam的epsilon如何影响学习率的Scaling Law？"
T["11736"] = "如何更科学地估计矩阵的谱范数？"

# ---------- expected assignment ----------
TIER_CODE = {"★": "A", "☆": "B", "数": "M", "生": "G", "N": "N", "优": "F"}
TIER_NAME = {"A": "★ 必读", "B": "☆ 选读", "M": "支线·数学", "G": "支线·生成", "N": "支线·NLP", "F": "支线·优化前沿"}
TIER_BADGE = {"A": "★", "B": "☆", "M": "数", "G": "生", "N": "N", "F": "优"}
expected = {}
for line in open(SRC / "data" / "assign.txt"):
    p = line.split()
    for i in p[2:]:
        expected[i] = (int(p[0]), p[1])
found = {}
problems = []

def art_li(i, tier):
    t = html.escape(T[i])
    return (f'<li class="art t{tier}" data-id="{i}"><label><input type="checkbox" data-id="{i}">'
            f'<span class="badge b{tier}">{TIER_BADGE[tier]}</span></label>'
            f'<a href="https://kexue.fm/archives/{i}" target="_blank" rel="noopener">《{t}》</a>')

def linkify(s):
    def rep(m):
        i = m.group(1)
        if i in T:
            return f'[{i}](https://kexue.fm/archives/{i} "《{T[i]}》")'
        return i
    return re.sub(r"(?<![\d.\w/])(\d{3,5})(?![\d.])", rep, s)

def inline(s):
    return md.renderInline(linkify(s))

def render_kx(block, week):
    out = ['<div class="kx">']
    open_ul = False
    def ensure_ul():
        nonlocal open_ul
        if not open_ul:
            out.append('<ul class="artlist">'); open_ul = True
    def close_ul():
        nonlocal open_ul
        if open_ul:
            out.append('</ul>'); open_ul = False
    for raw in block.strip("\n").split("\n"):
        line = raw.strip()
        if not line:
            continue
        if line.startswith("顺序："):
            close_ul(); out.append(f'<p class="order"><b>阅读顺序：</b>{inline(line[3:])}</p>'); continue
        if line.startswith("# "):
            close_ul(); out.append(f'<h4>{inline(line[2:])}</h4>'); continue
        m = re.match(r"^(★|☆|数|生|N|优)\s+([\d,]+)\s*\|?(.*)$", line)
        if not m:
            problems.append(f"W{week}: bad kx line: {line}"); continue
        tier = TIER_CODE[m.group(1)]
        ids = m.group(2).split(",")
        fields = [f.strip() for f in m.group(3).split("|")] if m.group(3).strip() else []
        for i in ids:
            if i not in T:
                problems.append(f"W{week}: unknown id {i}")
            if i in found:
                problems.append(f"W{week}: duplicate id {i} (also W{found[i][0]})")
            found[i] = (week, tier)
        ensure_ul()
        if tier == "A":
            i = ids[0]
            what, focus, link = (fields + ["", "", ""])[:3]
            parts = []
            if what: parts.append(f'<div><b>讲什么：</b>{inline(what)}</div>')
            if focus: parts.append(f'<div><b>盯住：</b>{inline(focus)}</div>')
            if link: parts.append(f'<div><b>对应：</b>{inline(link)}</div>')
            out.append(art_li(i, tier) + f'<div class="guide">{"".join(parts)}</div></li>')
        else:
            note = fields[0] if fields else ""
            if len(ids) == 1:
                tail = f'<span class="note">：{inline(note)}</span>' if note else ""
                out.append(art_li(ids[0], tier) + tail + "</li>")
            else:
                out.append(f'<li class="grp t{tier}">' + (f'<div class="note">{inline(note)}</div>' if note else "") + '<ul class="artlist">')
                for i in ids:
                    out.append(art_li(i, tier) + "</li>")
                out.append("</ul></li>")
    close_ul()
    out.append("</div>")
    return "\n".join(out)

def render_body(text, week):
    blocks = []
    def repl(m):
        blocks.append(render_kx(m.group(1), week))
        return f"\n<!--KX{len(blocks)-1}-->\n"
    text = re.sub(r":::kx\n(.*?)\n:::", repl, text, flags=re.S)
    h = md.render(text)
    for k, b in enumerate(blocks):
        h = h.replace(f"<!--KX{k}-->", b)
    return h

# ---------- weeks ----------
weeks = []
for f in sorted(SRC.glob("weeks_*.md")):
    cur = None
    for line in open(f, encoding="utf-8"):
        if line.startswith("=== "):
            if cur: weeks.append(cur)
            w, title, dates, hours = [x.strip() for x in line[4:].split("|")]
            cur = {"w": int(w), "title": title, "dates": dates, "hours": hours, "body": ""}
        else:
            cur["body"] += line
    if cur: weeks.append(cur)
weeks.sort(key=lambda x: x["w"])
assert [x["w"] for x in weeks] == list(range(24)), [x["w"] for x in weeks]

week_counts = collections.Counter(v[0] for v in expected.values())
sections = []
for wk in weeks:
    body = render_body(wk["body"], wk["w"])
    n = week_counts.get(wk["w"], 0)
    cnt = f'<span class="wkprog" data-week="{wk["w"]}"></span>' if n else ""
    sections.append(
        f'<section id="w{wk["w"]}" class="week"><h2>第 {wk["w"]} 周｜{html.escape(wk["title"])}</h2>'
        f'<p class="meta">{html.escape(wk["dates"])} · {html.escape(wk["hours"])}'
        + (f' · 科学空间 {n} 篇 {cnt}' if n else "") + f'</p>{body}</section>')

# ---------- verify ----------
for i, v in expected.items():
    if i not in found:
        problems.append(f"missing in pages: {i} expected W{v[0]} {v[1]}")
    elif found[i] != v:
        problems.append(f"mismatch {i}: page {found[i]} vs assign {v}")
for i in found:
    if i not in expected:
        problems.append(f"extra id on pages: {i}")
if problems:
    print("\n".join(problems)); sys.exit(1)
print("verified", len(found), "articles")

# ---------- checklist ----------
cl = open(SRC / "data" / "checklist.md", encoding="utf-8").read()
stats_md = cl.split("\n**第 0 周")[0]
lines = stats_md.split("\n")
tot_line = lines[0]
tables = "\n".join(lines[1:])
# split the two tables
t1, t2 = tables.split("\n|系列|")
t2 = "|系列|" + t2
tier_tot = collections.Counter(v[1] for v in expected.values())
chk = [f'<section id="checklist"><h2>清单：{len(expected)} 篇</h2>',
       f'<p>★ 必读 {tier_tot["A"]} 篇、☆ 选读 {tier_tot["B"]} 篇；支线 {tier_tot["M"]+tier_tot["G"]+tier_tot["N"]+tier_tot["F"]} 篇（数学 {tier_tot["M"]}、生成 {tier_tot["G"]}、NLP {tier_tot["N"]}、优化前沿 {tier_tot["F"]}）。这里的勾选框和各周导读里的同步。</p>',
       "<h3>每周篇数</h3>", md.render(t1.replace("|周|", "|周|", 1)),
       "<h3>系列覆盖</h3><p>\"全站\"按目录里抓到的编号计；生成扩散模型漫谈第八篇不在编号表里。</p>", md.render(t2),
       "<h3>逐周清单</h3>"]
order = {"A": 0, "B": 1, "M": 2, "G": 3, "N": 4, "F": 5}
for w in range(23):
    items = sorted([(t, i) for i, (ww, t) in expected.items() if ww == w], key=lambda x: (order[x[0]], int(x[1])))
    if not items: continue
    chk.append(f'<details class="clweek"><summary>第 {w} 周（{len(items)} 篇） <span class="wkprog" data-week="{w}"></span></summary><ul class="artlist">')
    for t, i in items:
        chk.append(art_li(i, t) + "</li>")
    chk.append("</ul></details>")
chk.append("</section>")

intro = md.render(open(SRC / "intro.md", encoding="utf-8").read())
materials = md.render(open(SRC / "materials.md", encoding="utf-8").read())
standards = md.render(open(SRC / "standards.md", encoding="utf-8").read())

nav = ['<a href="#overview">概览</a>', '<a href="#materials">材料总表</a>']
for wk in weeks:
    n = week_counts.get(wk["w"], 0)
    nav.append(f'<a href="#w{wk["w"]}"><span class="nw">W{wk["w"]}</span> {html.escape(wk["title"])}'
               + (f' <span class="wkprog" data-week="{wk["w"]}"></span>' if n else "") + "</a>")
nav += ['<a href="#standards">学会的标准</a>', '<a href="#checklist">清单（461 篇）</a>']

week_of = {i: v[0] for i, v in expected.items()}
tier_of = {i: v[1] for i, v in expected.items()}

page = open(SRC / "template.html", encoding="utf-8").read()
page = (page.replace("{{NAV}}", "\n".join(nav))
            .replace("{{INTRO}}", intro)
            .replace("{{MATERIALS}}", materials)
            .replace("{{WEEKS}}", "\n".join(sections))
            .replace("{{STANDARDS}}", standards)
            .replace("{{CHECKLIST}}", "\n".join(chk))
            .replace("{{DATA}}", json.dumps({"week": week_of, "tier": tier_of}, ensure_ascii=False)))
# open all external links in a new tab
page = re.sub(r'<a href="(https?://[^"]+)">', r'<a href="\1" target="_blank" rel="noopener">', page)
(OUT / "index.html").write_text(page, encoding="utf-8")
(OUT / ".nojekyll").write_text("")
print("wrote", OUT / "index.html", len(page))
