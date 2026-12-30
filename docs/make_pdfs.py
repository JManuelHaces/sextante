"""Build PDFs for the advisors: the run-3 notebook (without code) and the docs (with Mermaid
diagrams rendered), one PDF each plus one combined PDF.

    .venv/bin/python docs/make_pdfs.py [--out entregables/AAAA-MM-DD] [--with-code]

Needs Google Chrome (headless printing) and an internet connection (Mermaid is loaded from
a CDN). Python deps: nbconvert, markdown, pypdf.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import re
import subprocess
from pathlib import Path

import markdown
import nbformat
from nbconvert import HTMLExporter
from pypdf import PdfWriter

ROOT = Path(__file__).resolve().parents[1]
CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
DOCS = [
    ("1_resultados_corrida3", ROOT / "notebooks/resultados_run3.ipynb"),
    ("2_ideas_arquitecturas", ROOT / "docs/ideas_arquitecturas.md"),
    ("3_trabajo_previo", ROOT / "docs/trabajo_previo.md"),
]
CSS = """
@page { size: A4; margin: 16mm 14mm; }
body { font-family: -apple-system, "Helvetica Neue", Arial, sans-serif; font-size: 10.5pt;
       line-height: 1.45; color: #222; max-width: 100%; }
h1 { font-size: 20pt; border-bottom: 2px solid #ddd; padding-bottom: 4px; }
h2 { font-size: 15pt; margin-top: 22px; border-bottom: 1px solid #eee; padding-bottom: 3px; }
h3 { font-size: 12.5pt; margin-top: 16px; }
table { border-collapse: collapse; margin: 8px 0 12px; font-size: 9pt; width: 100%; }
th, td { border: 1px solid #ccc; padding: 4px 6px; vertical-align: top; text-align: left; }
th { background: #f3f3f3; }
code { background: #f4f4f4; padding: 1px 3px; border-radius: 3px; font-size: 9pt; }
pre { background: #f7f7f7; padding: 8px; border-radius: 4px; font-size: 8.5pt;
      white-space: pre-wrap; page-break-inside: avoid; }
pre.mermaid { background: white; text-align: center; }
pre.mermaid svg { max-height: 13cm !important; width: auto !important; height: auto;
                  max-width: 100% !important; }
blockquote { border-left: 4px solid #ddd; margin: 8px 0; padding: 2px 10px; color: #444;
             background: #fafafa; }
img { max-width: 100%; }
h2, h3 { page-break-after: avoid; }
"""


def chrome_pdf(html_path: Path, pdf_path: Path) -> None:
    subprocess.run(
        [
            CHROME,
            "--headless=new",
            "--disable-gpu",
            "--no-pdf-header-footer",
            "--virtual-time-budget=15000",
            f"--print-to-pdf={pdf_path}",
            html_path.as_uri(),
        ],
        check=True,
        capture_output=True,
    )


def notebook_html(path: Path, with_code: bool) -> str:
    nb = nbformat.read(path, as_version=4)
    exporter = HTMLExporter(template_name="lab", exclude_input=not with_code, embed_images=True)
    exporter.exclude_input_prompt = True
    exporter.exclude_output_prompt = True
    body, _ = exporter.from_notebook_node(nb, resources={"metadata": {"path": str(path.parent)}})
    style = "<style>" + CSS + " .jp-Cell { page-break-inside: avoid; } </style>"
    return body.replace("</head>", style + "</head>")


def normalise_md(text: str) -> str:
    """Python-Markdown needs a blank line before a list or table that follows a paragraph."""
    out: list[str] = []
    block = re.compile(r"^\s*([-*] |\d+\. |\|)")
    in_fence = False
    for line in text.splitlines():
        if line.startswith("```"):
            in_fence = not in_fence
        if not in_fence:  # nested items need 4 spaces in Python-Markdown (GitHub accepts 2-3)
            line = re.sub(r"^ {2,3}(?=[-*] |\d+\. )", "    ", line)
        if (
            not in_fence
            and not line.startswith(" ")
            and block.match(line)
            and out
            and out[-1].strip()
            and not block.match(out[-1])
            and not out[-1].startswith(("  ", "\t"))
        ):
            out.append("")
        out.append(line)
    return "\n".join(out)


def md_html(path: Path) -> str:
    text = normalise_md(path.read_text(encoding="utf-8"))

    def mermaid(m: re.Match) -> str:
        # wide left-to-right flows shrink to unreadable on A4: draw them top-down in print
        code = m.group(1).replace("flowchart LR", "flowchart TB")
        return f'\n<pre class="mermaid">{html.escape(code)}</pre>\n'

    text = re.sub(r"```mermaid\n(.*?)```", mermaid, text, flags=re.S)
    body = markdown.markdown(text, extensions=["tables", "fenced_code", "toc", "sane_lists"])
    return f"""<!DOCTYPE html><html lang="es"><head><meta charset="utf-8">
<title>{html.escape(path.stem)}</title><style>{CSS}</style>
<script type="module">
import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
mermaid.initialize({{ startOnLoad: false, theme: "neutral", htmlLabels: false,
                     flowchart: {{ htmlLabels: false }} }});
// one diagram at a time: rendering them together makes them overlap in print
const blocks = [...document.querySelectorAll("pre.mermaid")];
for (let i = 0; i < blocks.length; i++) {{
  const {{ svg }} = await mermaid.render("mmd" + i, blocks[i].textContent);
  blocks[i].innerHTML = svg;
}}
</script></head><body>{body}</body></html>"""


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "--out", type=Path, default=ROOT / "entregables" / dt.date.today().isoformat()
    )
    parser.add_argument("--with-code", action="store_true", help="keep the notebook's code cells")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    pdfs = []
    for name, src in DOCS:
        page = notebook_html(src, args.with_code) if src.suffix == ".ipynb" else md_html(src)
        html_path = args.out / f"{name}.html"
        html_path.write_text(page, encoding="utf-8")
        pdf = args.out / f"{name}.pdf"
        chrome_pdf(html_path, pdf)
        html_path.unlink()
        pdfs.append(pdf)
        print(f"wrote {pdf}")

    writer = PdfWriter()
    for pdf in pdfs:
        writer.append(str(pdf))
    combined = args.out / "sextante_corrida3_completo.pdf"
    with open(combined, "wb") as fh:
        writer.write(fh)
    print(f"wrote {combined}")


if __name__ == "__main__":
    main()
