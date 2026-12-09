# -*- coding: utf-8 -*-
"""论文 md → docx（用户定稿排版规范：正文宋体小四、标题黑体、
最小行距20磅(atLeast)、正文首行缩进2字符、表格文字宋体五号、
表格/图片/公式段落无首行缩进；$$..$$ 公式经 latex2mathml + MML2OMML.XSL
转 Word 原生 OMML，图题/表题居中宋体五号加粗）。"""
import re
from pathlib import Path

import latex2mathml.converter
from docx import Document
from docx.shared import Pt, Mm
from docx.enum.text import WD_LINE_SPACING, WD_ALIGN_PARAGRAPH
from docx.oxml.ns import qn
from lxml import etree

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "docs" / "论文-基于明暗分布先验的鱼类单图像三维形状重建.md"
DST = ROOT / "docs" / "论文-基于明暗分布先验的鱼类单图像三维形状重建.docx"
MML2OMML = Path(r"C:\Program Files\Microsoft Office\root\Office16\MML2OMML.XSL")
TEXT_W = Mm(160)          # A4 210mm − 2×25mm 边距

doc = Document()
sec = doc.sections[0]
sec.page_width, sec.page_height = Mm(210), Mm(297)
sec.left_margin = sec.right_margin = sec.top_margin = sec.bottom_margin = Mm(25)

_xslt = etree.XSLT(etree.parse(str(MML2OMML)))


def set_font(run, name="宋体", size=12, bold=False):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    run._element.rPr.rFonts.set(qn("w:eastAsia"), name)


def add_para(text, style="body", size=12, align=None, indent=True):
    p = doc.add_paragraph()
    if style == "title":
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    elif align == "center":
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    else:
        p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    pf = p.paragraph_format
    if style in ("body", "ref"):
        pf.line_spacing_rule = WD_LINE_SPACING.AT_LEAST
        pf.line_spacing = Pt(20)
        if indent and style == "body":
            pf.first_line_indent = Pt(24)   # 2 字符（小四 12pt×2）
    else:
        pf.line_spacing_rule = WD_LINE_SPACING.AT_LEAST
        pf.line_spacing = Pt(24)
    parts = re.split(r"(\*\*[^*]+\*\*)", text)
    for part in parts:
        if part.startswith("**") and part.endswith("**"):
            r = p.add_run(part[2:-2])
            set_font(r, "宋体" if style != "h" else "黑体", size, bold=True)
        else:
            r = p.add_run(part)
            fname = "黑体" if style in ("title", "h") else "宋体"
            set_font(r, fname, size, bold=(style in ("title", "h")))
    return p


def add_caption(text, keep_next=False):
    """图题/表题：居中、宋体五号加粗、无首行缩进。

    keep_next=True（表题）：与下方表格保持在同一页。
    """
    add_para(text, style="cap", size=10.5, align="center", indent=False)
    p = doc.paragraphs[-1]
    if keep_next:
        p.paragraph_format.keep_with_next = True
    for r in p.runs:
        r.font.bold = True


def add_image(rel_path):
    """![](rel) → 居中图片，宽度适配文本区。"""
    img = SRC.parent / rel_path
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.AT_LEAST
    p.paragraph_format.line_spacing = Pt(240)   # 预留高度，避免图片被行距压缩
    p.paragraph_format.keep_with_next = True    # 图片与其题注同页
    p.add_run().add_picture(str(img), width=TEXT_W)


def add_math(latex):
    """$$..$$ → MathML → OMML，独立居中公式段。"""
    mml = latex2mathml.converter.convert(" ".join(latex.split()))
    omml = _xslt(etree.fromstring(mml)).getroot()
    p = doc.add_paragraph()
    p.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.AT_LEAST
    p.paragraph_format.line_spacing = Pt(24)
    p._element.append(omml)


def add_table(rows):
    """markdown 表格 → docx 表格（宋体五号 10.5pt，无首行缩进）。"""
    data = [[c.strip() for c in r.strip().strip("|").split("|")] for r in rows]
    data = [r for r in data if not all(re.fullmatch(r"[-: ]+", c or "-") for c in r)]
    if not data:
        return
    ncol = max(len(r) for r in data)
    t = doc.add_table(rows=len(data), cols=ncol)
    t.style = "Table Grid"
    for i, row in enumerate(data):
        for j in range(ncol):
            cell = t.cell(i, j)
            cell.paragraphs[0].paragraph_format.line_spacing_rule = WD_LINE_SPACING.AT_LEAST
            cell.paragraphs[0].paragraph_format.line_spacing = Pt(12)
            cell.paragraphs[0].paragraph_format.first_line_indent = Pt(0)
            txt = row[j] if j < len(row) else ""
            txt = txt.replace("**", "")
            r = cell.paragraphs[0].add_run(txt)
            set_font(r, "宋体", 10.5, bold=(i == 0))


lines = SRC.read_text(encoding="utf-8").splitlines()
i = 0
last_kind = "other"     # 上一个输出块：img / tbl / other（题注识别用）
while i < len(lines):
    ln = lines[i]
    m_img = re.fullmatch(r"!\[\]\(([^)]+)\)", ln.strip())
    if ln.startswith("# "):
        add_para(ln[2:], style="title", size=16, indent=False)
        last_kind = "other"
    elif ln.startswith("## "):
        add_para(ln[3:], style="h", size=14, indent=False)
        last_kind = "other"
    elif ln.startswith("### "):
        add_para(ln[4:], style="h", size=12, indent=False)
        last_kind = "other"
    elif ln.strip().startswith("$$"):
        eq = [ln.strip().strip("$")]
        if not eq[0]:                      # $$ 单独成对占两行
            i += 1
            buf = []
            while i < len(lines) and not lines[i].strip().startswith("$$"):
                buf.append(lines[i])
                i += 1
            eq = buf
        add_math(" ".join(eq))
        last_kind = "other"
    elif m_img:
        add_image(m_img.group(1))
        last_kind = "img"
    elif re.match(r"^(图|表)\s*\d+", ln.strip()):
        kind = ln.strip()[0]
        j = i + 1                      # 前瞻跳过空行
        while j < len(lines) and not lines[j].strip():
            j += 1
        nxt_is_tbl = j < len(lines) and lines[j].startswith("|")
        if (kind == "图" and last_kind == "img") or \
           (kind == "表" and (last_kind == "tbl" or nxt_is_tbl)):
            add_caption(ln.strip(), keep_next=(kind == "表"))  # 图题/表题
        else:                              # 以"图 N/表 N"开头的正文叙述段
            add_para(ln.replace("*", ""), style="body")
        last_kind = "other"
    elif ln.startswith("|"):
        tbl = []
        while i < len(lines) and lines[i].startswith("|"):
            tbl.append(lines[i])
            i += 1
        add_table(tbl)
        last_kind = "tbl"
        continue
    elif ln.startswith("[") or (ln and lines[i - 1].startswith("[") if i > 0 else False):
        add_para(ln, style="ref", size=9, indent=False)
        last_kind = "other"
    elif ln.strip() == "":
        pass
    else:
        add_para(ln.replace("*", ""), style="body")
        last_kind = "other"
    i += 1

doc.save(DST)
print("saved ->", DST)
