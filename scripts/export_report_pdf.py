"""Export docs/Phase2_Technical_Report.md (with EDA figures) to PDF using PyMuPDF (fitz)."""

import html
import re
from pathlib import Path

import fitz

BASE_DIR = Path(__file__).resolve().parent.parent
MD_PATH = BASE_DIR / "docs" / "Phase2_Technical_Report.md"
PDF_PATH = BASE_DIR / "docs" / "Phase2_Technical_Report.pdf"
EDA_DIR = BASE_DIR / "dataset" / "visualizations" / "phase2_eda"

CSS = """
body { font-family: Helvetica, Arial, sans-serif; font-size: 10pt; line-height: 1.45; color: #1a202c; }
h1 { font-size: 18pt; color: #1a365d; border-bottom: 2px solid #2b6cb0; padding-bottom: 4px; margin-top: 0; }
h2 { font-size: 13pt; color: #2b6cb0; margin-top: 16px; border-bottom: 1px solid #cbd5e0; padding-bottom: 2px; }
h3 { font-size: 11pt; color: #2d3748; margin-top: 12px; }
p { margin: 6px 0; text-align: justify; }
ul, ol { margin: 6px 0 6px 18px; }
li { margin: 3px 0; }
code { font-family: Courier, monospace; font-size: 8.8pt; background-color: #edf2f7; padding: 1px 3px; }
pre { font-family: Courier, monospace; font-size: 8pt; background-color: #f7fafc; border: 1px solid #cbd5e0; padding: 8px; white-space: pre-wrap; }
table { width: 100%; border-collapse: collapse; margin: 10px 0; font-size: 8.3pt; }
th { background-color: #2b6cb0; color: #ffffff; text-align: left; padding: 5px; border: 1px solid #cbd5e0; }
td { padding: 4px 5px; border: 1px solid #cbd5e0; }
tr:nth-child(even) td { background-color: #f7fafc; }
.fig-box { margin: 12px 0; text-align: center; page-break-inside: avoid; }
.fig-cap { font-size: 8.5pt; color: #4a5568; margin-top: 4px; }
"""


def inline_fmt(text: str) -> str:
    text = html.escape(text)
    text = re.sub(r"`([^`]+)`", r"<code>\1</code>", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    text = re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)
    return text


def md_to_html(md_text: str) -> str:
    lines = md_text.splitlines()
    out = []
    i = 0
    in_code = False
    code_buf = []

    while i < len(lines):
        line = lines[i]
        if line.strip().startswith("```"):
            if not in_code:
                in_code = True
                code_buf = []
            else:
                in_code = False
                out.append(f"<pre>{html.escape(chr(10).join(code_buf))}</pre>")
            i += 1
            continue
        if in_code:
            code_buf.append(line)
            i += 1
            continue

        stripped = line.strip()
        if not stripped:
            i += 1
            continue
        if stripped == "---":
            out.append("<hr/>")
            i += 1
            continue
        if stripped.startswith("# "):
            out.append(f"<h1>{inline_fmt(stripped[2:])}</h1>")
            i += 1
            continue
        if stripped.startswith("## "):
            out.append(f"<h2>{inline_fmt(stripped[3:])}</h2>")
            i += 1
            continue
        if stripped.startswith("### "):
            out.append(f"<h3>{inline_fmt(stripped[4:])}</h3>")
            i += 1
            continue

        # Tables
        if stripped.startswith("|") and i + 1 < len(lines) and lines[i + 1].strip().startswith("|"):
            headers = [c.strip() for c in stripped.strip("|").split("|")]
            i += 2  # skip separator row
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                rows.append([c.strip() for c in lines[i].strip().strip("|").split("|")])
                i += 1
            tbl = ["<table><thead><tr>"]
            for h in headers:
                tbl.append(f"<th>{inline_fmt(h)}</th>")
            tbl.append("</tr></thead><tbody>")
            for r in rows:
                tbl.append("<tr>")
                for c in r:
                    tbl.append(f"<td>{inline_fmt(c)}</td>")
                tbl.append("</tr>")
            tbl.append("</tbody></table>")
            out.append("".join(tbl))
            continue

        # Bullet lists
        if stripped.startswith("- ") or re.match(r"^\d+\.\s", stripped):
            is_ol = bool(re.match(r"^\d+\.\s", stripped))
            tag = "ol" if is_ol else "ul"
            out.append(f"<{tag}>")
            while i < len(lines):
                s = lines[i].strip()
                if is_ol and re.match(r"^\d+\.\s", s):
                    item = re.sub(r"^\d+\.\s", "", s)
                    out.append(f"<li>{inline_fmt(item)}</li>")
                elif not is_ol and s.startswith("- "):
                    out.append(f"<li>{inline_fmt(s[2:])}</li>")
                else:
                    break
                i += 1
            out.append(f"</{tag}>")
            continue

        out.append(f"<p>{inline_fmt(stripped)}</p>")
        i += 1

    # Append EDA figures section
    figs = [
        ("top50_coco_objects.png", "Figure 1: Top 50 COCO Object Categories in the 10,000-image Knowledge Base."),
        ("before_after_caption_length.png", "Figure 2: Caption Token Length Distribution Before vs. After Preprocessing."),
        ("object_cooccurrence_heatmap.png", "Figure 3: Top-15 Object Co-occurrence Heatmap (Train KB)."),
        ("pos_distribution.png", "Figure 4: Part-of-Speech (POS) Distribution across 5,000 Train Captions."),
        ("diversity_attributes_context.png", "Figure 5: Color Attribute and Scene Context Diversity."),
    ]
    out.append("<h2>Appendix: Exploratory Data Analysis Visualizations</h2>")
    for fname, caption in figs:
        fpath = EDA_DIR / fname
        if fpath.exists():
            out.append(
                f'<div class="fig-box">'
                f'<img src="{fname}" style="width: 460px;"/>'
                f'<div class="fig-cap">{html.escape(caption)}</div>'
                f'</div>'
            )

    return "\n".join(out)


def main():
    md_text = MD_PATH.read_text(encoding="utf-8")
    body_html = md_to_html(md_text)
    full_html = f"<html><head><style>{CSS}</style></head><body>{body_html}</body></html>"

    arch = fitz.Archive(str(EDA_DIR))
    story = fitz.Story(html=full_html, archive=arch)
    mediabox = fitz.paper_rect("a4")
    where = mediabox + (42, 42, -42, -42)

    writer = fitz.DocumentWriter(str(PDF_PATH))
    more = True
    pages = 0
    while more:
        dev = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(dev, None)
        writer.end_page()
        pages += 1
    writer.close()
    print(f"Exported PDF: {PDF_PATH} ({pages} pages, {PDF_PATH.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
