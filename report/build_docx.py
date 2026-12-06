"""Build report/REPORT.docx (and an HTML/PDF preview) from report/REPORT.md.

Supports the small Markdown subset the report uses: #/##/### headings,
paragraphs, **bold**, *italic*, `code`, bullet and numbered lists, pipe tables,
images `![caption](path){w=3.2}` (width in inches) and <!-- comments -->.

    python main.py report            # or: python report/build_docx.py
"""
from __future__ import annotations

import html
import re
import shutil
import subprocess
from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Inches, Mm, Pt, RGBColor

HERE = Path(__file__).resolve().parent
SRC = HERE / "REPORT.md"
OUT_DOCX = HERE / "REPORT.docx"
OUT_HTML = HERE / "REPORT_preview.html"
OUT_PDF = HERE / "REPORT_preview.pdf"
INLINE = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*|`[^`]+`)")
IMAGE = re.compile(r"^!\[(?P<cap>[^\]]*)\]\((?P<path>[^)]+)\)(\{w=(?P<w>[\d.]+)\})?\s*$")


# ---------------------------------------------------------------------------
# Markdown -> blocks
# ---------------------------------------------------------------------------


def parse(md: str) -> list[tuple]:
    md = re.sub(r"<!--.*?-->", "", md, flags=re.S)
    blocks, para, lines = [], [], md.splitlines()

    def flush():
        if para:
            blocks.append(("p", " ".join(para)))
            para.clear()

    i = 0
    while i < len(lines):
        line = lines[i].rstrip()
        if not line.strip():
            flush()
        elif line.startswith("#"):
            flush()
            level = len(line) - len(line.lstrip("#"))
            blocks.append(("h", level, line[level:].strip()))
        elif line.lstrip().startswith("|"):
            flush()
            rows = []
            while i < len(lines) and lines[i].lstrip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            blocks.append(("table", rows))
            continue
        elif IMAGE.match(line.strip()):
            flush()
            m = IMAGE.match(line.strip())
            blocks.append(("img", m["path"], m["cap"], float(m["w"]) if m["w"] else 6.0))
        elif re.match(r"^\s*[-*] ", line):
            flush()
            blocks.append(("li", re.sub(r"^\s*[-*] ", "", line)))
        elif re.match(r"^\s*\d+\. ", line):
            flush()
            blocks.append(("ol", re.sub(r"^\s*\d+\. ", "", line)))
        else:
            para.append(line.strip())
        i += 1
    flush()
    return blocks


# ---------------------------------------------------------------------------
# DOCX
# ---------------------------------------------------------------------------


def _runs(par, text: str, size: float | None = None, bold_all: bool = False) -> None:
    for tok in INLINE.split(text):
        if not tok:
            continue
        if tok.startswith("**"):
            r = par.add_run(tok[2:-2])
            r.bold = True
        elif tok.startswith("`"):
            r = par.add_run(tok[1:-1])
            r.font.name = "Consolas"
        elif tok.startswith("*"):
            r = par.add_run(tok[1:-1])
            r.italic = True
        else:
            r = par.add_run(tok)
        if bold_all:
            r.bold = True
        if size:
            r.font.size = Pt(size)


def _shade(cell, hex_fill: str) -> None:
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def build_docx(blocks, out: Path = OUT_DOCX) -> None:
    doc = Document()
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)  # A4, like the PDF preview used for the page count
    sec.left_margin = sec.right_margin = Inches(0.7)
    sec.top_margin = sec.bottom_margin = Inches(0.6)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Calibri", Pt(10)
    st.paragraph_format.space_after = Pt(3)
    st.paragraph_format.line_spacing = 1.05
    for name, size in (("Title", 16), ("Heading 1", 12.5), ("Heading 2", 11), ("Heading 3", 10.5)):
        s = doc.styles[name]
        s.font.name, s.font.size = "Calibri", Pt(size)
        s.font.color.rgb = RGBColor(0x19, 0x19, 0x19)
        s.paragraph_format.space_before = Pt(8 if name != "Title" else 0)
        s.paragraph_format.space_after = Pt(3)

    for b in blocks:
        kind = b[0]
        if kind == "h":
            level, text = b[1], b[2]
            h = doc.add_heading(level=0 if level == 1 else level - 1)
            _runs(h, text)
        elif kind == "p":
            _runs(doc.add_paragraph(), b[1])
        elif kind in ("li", "ol"):
            p = doc.add_paragraph(style="List Bullet" if kind == "li" else "List Number")
            p.paragraph_format.space_after = Pt(1)
            _runs(p, b[1])
        elif kind == "table":
            rows = b[1]
            ncol = max(len(r) for r in rows)
            t = doc.add_table(rows=len(rows), cols=ncol)
            t.style = "Table Grid"
            t.alignment = WD_TABLE_ALIGNMENT.CENTER
            for ri, row in enumerate(rows):
                for ci in range(ncol):
                    cell = t.cell(ri, ci)
                    cell.text = ""
                    par = cell.paragraphs[0]
                    par.paragraph_format.space_after = Pt(0)
                    _runs(par, row[ci] if ci < len(row) else "", size=8, bold_all=(ri == 0))
                    if ri == 0:
                        _shade(cell, "EFEFEF")
            doc.add_paragraph().paragraph_format.space_after = Pt(0)
        elif kind == "img":
            path, cap, width = (HERE / b[1]).resolve(), b[2], b[3]
            if path.exists():
                doc.add_picture(str(path), width=Inches(width))
                doc.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
            if cap:
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                r = p.add_run(cap)
                r.italic, r.font.size = True, Pt(8.5)
    doc.save(out)


# ---------------------------------------------------------------------------
# HTML preview (+ PDF through headless Edge/Chrome, used to check the page count)
# ---------------------------------------------------------------------------


def _inline_html(text: str) -> str:
    out = []
    for tok in INLINE.split(text):
        if tok.startswith("**"):
            out.append(f"<b>{html.escape(tok[2:-2])}</b>")
        elif tok.startswith("`"):
            out.append(f"<code>{html.escape(tok[1:-1])}</code>")
        elif tok.startswith("*") and len(tok) > 1:
            out.append(f"<i>{html.escape(tok[1:-1])}</i>")
        else:
            out.append(html.escape(tok))
    return "".join(out)


def build_html(blocks, out: Path = OUT_HTML) -> None:
    css = """
    @page { size: A4; margin: 0.6in 0.7in; }
    body { font-family: Calibri, 'Segoe UI', sans-serif; font-size: 10pt; line-height: 1.25; color: #191919; }
    h1 { font-size: 16pt; margin: 0 0 4pt; } h2 { font-size: 12.5pt; margin: 9pt 0 3pt; }
    h3 { font-size: 11pt; margin: 7pt 0 3pt; } p { margin: 0 0 4pt; }
    ul, ol { margin: 0 0 4pt 18pt; padding: 0; } li { margin: 0 0 1pt; }
    table { border-collapse: collapse; margin: 3pt auto 6pt; font-size: 8pt; }
    th, td { border: 0.5pt solid #999; padding: 1pt 4pt; } th { background: #efefef; }
    figure { margin: 4pt 0; text-align: center; } figcaption { font-size: 8.5pt; font-style: italic; }
    code { font-family: Consolas, monospace; font-size: 9pt; }
    """
    parts, open_list = [f"<html><head><meta charset='utf-8'><style>{css}</style></head><body>"], None
    for b in blocks:
        kind = b[0]
        if kind in ("li", "ol"):
            tag = "ul" if kind == "li" else "ol"
            if open_list != tag:
                if open_list:
                    parts.append(f"</{open_list}>")
                parts.append(f"<{tag}>")
                open_list = tag
            parts.append(f"<li>{_inline_html(b[1])}</li>")
            continue
        if open_list:
            parts.append(f"</{open_list}>")
            open_list = None
        if kind == "h":
            parts.append(f"<h{b[1]}>{_inline_html(b[2])}</h{b[1]}>")
        elif kind == "p":
            parts.append(f"<p>{_inline_html(b[1])}</p>")
        elif kind == "table":
            rows = b[1]
            parts.append("<table>")
            for ri, row in enumerate(rows):
                tag = "th" if ri == 0 else "td"
                parts.append("<tr>" + "".join(f"<{tag}>{_inline_html(c)}</{tag}>" for c in row) + "</tr>")
            parts.append("</table>")
        elif kind == "img":
            src = (HERE / b[1]).resolve().as_uri()
            parts.append(f"<figure><img src='{src}' style='width:{b[3]}in'><figcaption>{html.escape(b[2])}"
                         f"</figcaption></figure>")
    if open_list:
        parts.append(f"</{open_list}>")
    parts.append("</body></html>")
    out.write_text("\n".join(parts), encoding="utf-8")


def _browser() -> str | None:
    for c in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
              r"C:\Program Files\Google\Chrome\Application\chrome.exe"):
        if Path(c).exists():
            return c
    return shutil.which("chromium") or shutil.which("google-chrome") or shutil.which("msedge")


def print_pdf(html_path: Path = OUT_HTML, pdf_path: Path = OUT_PDF) -> int | None:
    """Render the HTML preview to PDF and return its page count (None if no browser)."""
    exe = _browser()
    if exe is None:
        return None
    subprocess.run([exe, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                    f"--print-to-pdf={pdf_path}", html_path.resolve().as_uri()],
                   check=False, capture_output=True, timeout=120)
    if not pdf_path.exists():
        return None
    return len(re.findall(rb"/Type\s*/Page[^s]", pdf_path.read_bytes()))


def build() -> None:
    blocks = parse(SRC.read_text(encoding="utf-8"))
    build_docx(blocks)
    build_html(blocks)
    pages = print_pdf()
    print(f"wrote {OUT_DOCX}")
    print(f"preview {OUT_PDF}: {pages if pages is not None else '?'} pages (A4, same fonts and margins)")


if __name__ == "__main__":
    build()
