"""Render a markdown document in `docs/` to a paginated PDF.

Markdown -> HTML with python-markdown, then HTML -> PDF with headless Chrome
driven by puppeteer-core. Chrome is used rather than WeasyPrint because
WeasyPrint on Windows needs a GTK runtime that is not installed here, and
rather than LaTeX because none is installed either. Chrome is already on the
machine, and its print path supports the CSS this stylesheet needs.

The one thing Chrome's own `--print-to-pdf` cannot do is a running footer with
a page number, so the rendering goes through puppeteer's `headerTemplate` /
`footerTemplate` instead. That needs a one-off:

    cd <scratch>/pdfbuild && npm install puppeteer-core

Usage:
    python docs/build_pdf.py --md docs/P8_HANDBOOK.md --out docs/P8_HANDBOOK.pdf \
        --node-dir <scratch>/pdfbuild

`--html-only` stops after the HTML, which is the fast loop while editing.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path

CHROME_CANDIDATES = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
]

CSS = r"""
@page {
  size: A4;
  margin: 20mm 18mm 20mm 18mm;
}

:root {
  --ink: #16202e;
  --muted: #5a6b80;
  --rule: #d7dee8;
  --rule-soft: #e8edf3;
  --accent: #1f5fa8;
  --code-bg: #f4f6f9;
  --note-bg: #f6f8fb;
  --warn-bg: #fdf6ec;
  --warn-rule: #d98c21;
}

* { box-sizing: border-box; }

html { font-size: 10.2pt; }

body {
  margin: 0;
  font-family: "Charter", "Georgia", "Cambria", serif;
  color: var(--ink);
  line-height: 1.52;
  text-align: left;
  hyphens: none;
}

/* ---- headings ---------------------------------------------------------- */

h1, h2, h3, h4 {
  font-family: "Segoe UI Semibold", "Segoe UI", "Helvetica Neue", sans-serif;
  color: var(--ink);
  line-height: 1.22;
  margin: 0 0 .45em;
  break-after: avoid-page;
  break-inside: avoid-page;
}

/* A part divider ("# Part III · ...") gets a fresh page. A numbered chapter
   ("# 12. ...") does not: with 31 chapters that would spend a sixth of the
   document on white space. It gets a heavy rule and is kept with the text
   that follows instead. */
h1 {
  font-size: 20pt;
  letter-spacing: -0.012em;
  break-before: page;
  padding-bottom: .3em;
  border-bottom: 2px solid var(--accent);
  margin-bottom: .9em;
}

h1.chapter {
  break-before: auto;
  margin-top: 1.9em;
  font-size: 17pt;
  padding-bottom: .22em;
  border-bottom-width: 1.5px;
}

/* Never leave a chapter heading alone at the foot of a page. */
h1.chapter + p, h1.chapter + blockquote, h1.chapter + h2 { break-before: avoid; }

h1.no-break, h1:first-of-type { break-before: avoid; }

h2 {
  font-size: 13.4pt;
  margin-top: 1.5em;
  color: #11304f;
}

h3 {
  font-size: 11.3pt;
  margin-top: 1.25em;
  color: #27405a;
}

h4 {
  font-size: 10.4pt;
  margin-top: 1em;
  color: var(--muted);
  text-transform: uppercase;
  letter-spacing: .06em;
}

p { margin: 0 0 .7em; orphans: 3; widows: 3; }

a { color: var(--accent); text-decoration: none; }

strong { font-weight: 700; }

ul, ol { margin: 0 0 .75em; padding-left: 1.4em; }
li { margin-bottom: .3em; }
li > ul, li > ol { margin-top: .3em; margin-bottom: .2em; }

hr {
  border: 0;
  border-top: 1px solid var(--rule);
  margin: 1.6em 0;
}

/* ---- code -------------------------------------------------------------- */

code, kbd, pre {
  font-family: "Cascadia Mono", "Consolas", "DejaVu Sans Mono", monospace;
}

p code, li code, td code, h2 code, h3 code, h4 code {
  font-size: .86em;
  background: var(--code-bg);
  border: 1px solid var(--rule-soft);
  border-radius: 3px;
  padding: .06em .3em;
  white-space: nowrap;
}

pre {
  background: var(--code-bg);
  border: 1px solid var(--rule-soft);
  border-left: 3px solid var(--accent);
  border-radius: 3px;
  padding: .62em .8em;
  margin: 0 0 .9em;
  font-size: 8.3pt;
  line-height: 1.42;
  overflow-wrap: break-word;
  white-space: pre-wrap;
  break-inside: avoid-page;
}

pre code { background: none; border: 0; padding: 0; font-size: inherit; white-space: pre-wrap; }

/* A long listing may not fit a page; let those break rather than overflow. */
pre.long { break-inside: auto; }

/* Pygments, toned for print. */
.codehilite .k, .codehilite .kn, .codehilite .kd, .codehilite .kc { color: #0b4f9e; font-weight: 600; }
.codehilite .nf, .codehilite .nd { color: #7331a8; }
.codehilite .nc { color: #0a6b63; font-weight: 600; }
.codehilite .s, .codehilite .s1, .codehilite .s2, .codehilite .sd, .codehilite .se { color: #167150; }
.codehilite .c, .codehilite .c1, .codehilite .cm { color: #6b7a8c; font-style: italic; }
.codehilite .mi, .codehilite .mf, .codehilite .mh { color: #a3532b; }
.codehilite .o, .codehilite .ow { color: #30435a; }
.codehilite .bp, .codehilite .nb { color: #0a6b63; }

/* ---- tables ------------------------------------------------------------ */

table {
  width: 100%;
  border-collapse: collapse;
  margin: .3em 0 1.1em;
  font-size: 8.8pt;
  break-inside: avoid-page;
}

thead { display: table-header-group; }

th, td {
  border-bottom: 1px solid var(--rule-soft);
  padding: .34em .5em;
  text-align: left;
  vertical-align: top;
}

th {
  font-family: "Segoe UI Semibold", "Segoe UI", sans-serif;
  font-size: 8.2pt;
  text-transform: uppercase;
  letter-spacing: .045em;
  color: var(--muted);
  border-bottom: 1.5px solid var(--rule);
  white-space: nowrap;
}

tbody tr:last-child td { border-bottom: 1px solid var(--rule); }

/* A table that is mostly numbers reads better right-aligned; the markdown
   `---:` alignment carries through as inline style, so nothing to do here. */

/* ---- callouts ---------------------------------------------------------- */

blockquote {
  margin: 0 0 1em;
  padding: .6em .85em;
  background: var(--note-bg);
  border-left: 3px solid var(--accent);
  border-radius: 0 3px 3px 0;
  break-inside: avoid-page;
}

blockquote p:last-child { margin-bottom: 0; }

blockquote.warn {
  background: var(--warn-bg);
  border-left-color: var(--warn-rule);
}

/* ---- title page -------------------------------------------------------- */

.titlepage {
  break-after: page;
  padding-top: 42mm;
  text-align: left;
}

.titlepage .eyebrow {
  font-family: "Segoe UI Semibold", "Segoe UI", sans-serif;
  font-size: 9pt;
  letter-spacing: .18em;
  text-transform: uppercase;
  color: var(--accent);
  margin-bottom: 1.6em;
}

.titlepage h1 {
  break-before: avoid;
  border: 0;
  font-size: 30pt;
  line-height: 1.1;
  letter-spacing: -0.02em;
  margin-bottom: .35em;
  padding: 0;
}

.titlepage .subtitle {
  font-size: 13pt;
  color: var(--muted);
  line-height: 1.4;
  margin-bottom: 3.2em;
  max-width: 34em;
}

.titlepage .meta {
  font-size: 9.4pt;
  color: var(--muted);
  border-top: 1px solid var(--rule);
  padding-top: 1.1em;
  line-height: 1.75;
}

.titlepage .meta b { color: var(--ink); font-weight: 600; }

/* ---- table of contents ------------------------------------------------- */

.toc { break-after: page; }
.toc h1 { break-before: avoid; }
.toc ul { list-style: none; padding-left: 0; margin: 0; }
.toc > ul > li { margin: .5em 0 .1em; font-weight: 600; font-size: 10pt; }
.toc ul ul { padding-left: 1.1em; margin: .15em 0 .4em; }
.toc ul ul li { font-weight: 400; font-size: 9.1pt; color: #34485e; margin-bottom: .12em; }
.toc ul ul ul { display: none; }
.toc a { color: inherit; }

/* ---- misc -------------------------------------------------------------- */

.lead {
  font-size: 11pt;
  color: #24364a;
  border-left: 3px solid var(--rule);
  padding-left: .9em;
  margin-bottom: 1.4em;
}

.keep { break-inside: avoid-page; }
"""

HEADER = """
<div style="font-family:'Segoe UI',sans-serif;font-size:7pt;color:#8a99ab;
            width:100%;padding:0 18mm;display:flex;justify-content:space-between;">
  <span>{title}</span><span>{subject}</span>
</div>
"""

FOOTER = """
<div style="font-family:'Segoe UI',sans-serif;font-size:7.5pt;color:#8a99ab;
            width:100%;padding:0 18mm;display:flex;justify-content:space-between;">
  <span>{foot}</span>
  <span><span class="pageNumber"></span> / <span class="totalPages"></span></span>
</div>
"""

RENDER_JS = r"""
const puppeteer = require('puppeteer-core');
const fs = require('fs');
const cfg = JSON.parse(fs.readFileSync(process.argv[2], 'utf8'));

(async () => {
  const browser = await puppeteer.launch({
    executablePath: cfg.chrome,
    headless: 'shell',
    args: ['--no-sandbox', '--disable-gpu', '--font-render-hinting=none'],
  });
  const page = await browser.newPage();
  await page.goto('file:///' + cfg.html.replace(/\\/g, '/'), { waitUntil: 'networkidle0' });
  await page.pdf({
    path: cfg.pdf,
    format: 'A4',
    printBackground: true,
    displayHeaderFooter: true,
    headerTemplate: cfg.header,
    footerTemplate: cfg.footer,
    margin: { top: '20mm', bottom: '18mm', left: '18mm', right: '18mm' },
  });
  await browser.close();
  console.log('wrote ' + cfg.pdf);
})().catch(e => { console.error(e); process.exit(1); });
"""


def find_chrome() -> str:
    for c in CHROME_CANDIDATES:
        if Path(c).exists():
            return c
    raise SystemExit("No Chrome or Edge found; edit CHROME_CANDIDATES.")


def split_front_matter(text: str) -> tuple[dict, str]:
    """Pull a leading `---` YAML-ish block of simple `key: value` lines."""
    if not text.startswith("---\n"):
        return {}, text
    end = text.find("\n---\n", 4)
    if end == -1:
        return {}, text
    meta = {}
    for line in text[4:end].splitlines():
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    return meta, text[end + 5:]


def build_html(md_text: str, meta: dict) -> str:
    import markdown

    md = markdown.Markdown(
        extensions=["extra", "codehilite", "toc", "sane_lists", "attr_list"],
        extension_configs={
            "codehilite": {"guess_lang": False, "noclasses": False},
            "toc": {"toc_depth": "1-3"},
        },
    )
    body = md.convert(md_text)
    toc = md.toc

    # A numbered `# 12. ...` is a chapter; an unnumbered `# Part III ...` is a
    # part divider. Only the latter earns a page of its own -- see the CSS.
    body = re.sub(
        r'<h1 id="([^"]*)">(\s*\d+\.\s)',
        lambda m: f'<h1 class="chapter" id="{m.group(1)}">{m.group(2)}',
        body,
    )

    # `>!` at the start of a blockquote marks it as a warning callout. The
    # marker survives into the rendered HTML, so swap it for the class here.
    body = body.replace("<blockquote>\n<p>!!", '<blockquote class="warn">\n<p>')

    # Long listings get to break across pages; short ones stay whole.
    def mark_long(m: str) -> str:
        return m

    out = re.sub(
        r"<pre>((?:(?!</pre>).)*)</pre>",
        lambda m: ('<pre class="long">' if m.group(1).count("\n") > 26 else "<pre>")
        + m.group(1)
        + "</pre>",
        body,
        flags=re.S,
    )

    title = meta.get("title", "Documentation")
    subtitle = meta.get("subtitle", "")
    eyebrow = meta.get("eyebrow", "")
    metalines = "".join(
        f"<div><b>{k[5:].replace('_', ' ').title()}</b> &nbsp; {v}</div>"
        for k, v in meta.items()
        if k.startswith("meta_")
    )

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><title>{title}</title>
<style>{CSS}</style></head><body>
<section class="titlepage">
  <div class="eyebrow">{eyebrow}</div>
  <h1>{title}</h1>
  <div class="subtitle">{subtitle}</div>
  <div class="meta">{metalines}</div>
</section>
<nav class="toc"><h1 class="no-break">Contents</h1>{toc}</nav>
{out}
</body></html>"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--node-dir", help="directory holding node_modules/puppeteer-core")
    ap.add_argument("--html-only", action="store_true")
    a = ap.parse_args()

    md_path = Path(a.md)
    meta, text = split_front_matter(md_path.read_text("utf-8"))
    html = build_html(text, meta)

    html_path = Path(a.out).with_suffix(".html")
    html_path.write_text(html, encoding="utf-8")
    print(f"wrote {html_path}  ({len(html):,} bytes)")
    if a.html_only:
        return

    node_dir = Path(a.node_dir or ".").resolve()
    if not (node_dir / "node_modules" / "puppeteer-core").is_dir():
        raise SystemExit(f"puppeteer-core not found under {node_dir}")

    cfg = {
        "chrome": find_chrome(),
        "html": str(html_path.resolve()),
        "pdf": str(Path(a.out).resolve()),
        "header": HEADER.format(
            title=meta.get("title", ""), subject=meta.get("running_head", "")
        ),
        "footer": FOOTER.format(foot=meta.get("running_foot", "")),
    }
    cfg_path = node_dir / "_render_cfg.json"
    cfg_path.write_text(json.dumps(cfg), encoding="utf-8")
    (node_dir / "_render.js").write_text(RENDER_JS, encoding="utf-8")

    r = subprocess.run(
        ["node", "_render.js", str(cfg_path)], cwd=node_dir,
        capture_output=True, text=True,
    )
    sys.stdout.write(r.stdout)
    if r.returncode != 0:
        sys.stderr.write(r.stderr)
        raise SystemExit(r.returncode)


if __name__ == "__main__":
    main()
