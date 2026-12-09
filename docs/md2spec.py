# -*- coding: utf-8 -*-
"""通用 md -> docx_create spec JSON 生成器（中文申报书/报告用）

用法: python md2spec.py <输入.md> <输出spec.json>

支持的 md 子集（与 apply_cn_format.py / CaptionFig 样式配套）:
- #/##/... 标题 -> heading
- 普通段落（支持段内 **粗体** 与 ^[n]/^[n,m] 上标引用拆 runs，可共存）
- - 开头列表 -> 逐项 paragraph(style=List Bullet, runs=…)（bullet_list 不支持 runs，
  含粗体/上标的列表项必须逐项渲染）
- | 表格 |（md 标准分隔行）-> Table Grid 表格（单元格支持粗体）
- ![题](figs/xx.png) 后空行再跟"图N 题注"行 -> image(150mm) + CaptionFig 题注段
- --- 与空行忽略

上标引用约定：正文中写 ^[n] 或 ^[n,m]，渲染为真上标 run（superscript=True），
docx_create 需支持 superscript run 属性（v1.1+ 已补）。

页面：A4 四边 25mm（spec 键必须是 margins_mm，写成 margin 会被静默忽略），页码页脚。
后续管线：docx_create.py spec.json out.docx -> apply_cn_format.py out.docx -> bold_hei.py -> 验证断言。
"""
import os, re, json, sys

BASE = os.path.dirname(os.path.abspath(__file__))
md_file, out_spec = sys.argv[1], sys.argv[2]
md = open(os.path.join(BASE, md_file), encoding='utf-8').read()

blocks = []


def runs_from(text):
    """**粗体** 与 ^[n] 上标拆分为 runs（可共存：先按粗体分块，块内再拆上标）"""
    runs = []
    parts = re.split(r'(\*\*.+?\*\*)', text)
    for part in parts:
        if not part:
            continue
        bold = part.startswith('**') and part.endswith('**')
        seg = part[2:-2] if bold else part
        for piece in re.split(r'(\^\[[0-9,\-]+\])', seg):
            if not piece:
                continue
            if re.fullmatch(r'\^\[[0-9,\-]+\]', piece):
                runs.append({'text': piece[1:], 'bold': bold, 'superscript': True})
            else:
                runs.append({'text': piece, 'bold': bold})
    return runs or [{'text': text}]


def add_table(rows):
    header = [c.strip() for c in rows[0].strip().strip('|').split('|')]
    body = [[c.strip() for c in r.strip().strip('|').split('|')] for r in rows[2:]]
    blocks.append({'type': 'table', 'header': [runs_from(h) for h in header],
                   'rows': [[runs_from(c) for c in r] for r in body], 'style': 'Table Grid'})


lines = md.split('\n')
i = 0
while i < len(lines):
    t = lines[i].strip()
    # 图片 + 可选题注（跳过空行找"图N "开头的行）
    if t.startswith('![') and '](' in t:
        rel = t[t.index('](')+2:t.rindex(')')]
        blocks.append({'type': 'image', 'path': os.path.join(BASE, rel), 'width_mm': 150})
        i += 1
        j = i
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j < len(lines) and re.match(r'^图\d+ ', lines[j].strip()):
            blocks.append({'type': 'paragraph', 'style': 'CaptionFig', 'text': lines[j].strip()})
            j += 1
        else:
            j = i
        i = j
        continue
    if t.startswith('|') and i + 1 < len(lines) and re.match(r'^\|[\s:-]+\|', lines[i+1].strip()):
        rows = []
        while i < len(lines) and lines[i].strip().startswith('|'):
            rows.append(lines[i]); i += 1
        add_table(rows)
        continue
    if t.startswith('#'):
        m = re.match(r'(#+)\s*(.*)', t)
        blocks.append({'type': 'heading', 'level': len(m.group(1)), 'text': m.group(2)}); i += 1; continue
    if t.startswith('- '):
        items = []
        while i < len(lines) and lines[i].strip().startswith('- '):
            items.append(lines[i].strip()[2:]); i += 1
        # 逐项渲染（List Bullet 样式），支持粗体/上标 runs
        for it in items:
            blocks.append({'type': 'paragraph', 'style': 'List Bullet', 'runs': runs_from(it)})
        continue
    if t == '---' or t == '':
        i += 1; continue
    if '**' in t or '^[' in t:
        blocks.append({'type': 'paragraph', 'runs': runs_from(t)})
    else:
        blocks.append({'type': 'paragraph', 'text': t})
    i += 1

spec = {
    'page': {'size': 'A4', 'margins_mm': {'top': 25, 'bottom': 25, 'left': 25, 'right': 25}},
    'footer_page_numbers': True,
    'styles': [
        {'name': 'CaptionFig', 'base': 'Normal', 'font': '黑体', 'size_pt': 10.5, 'bold': False, 'color': '333333'},
    ],
    'blocks': blocks,
}
json.dump(spec, open(os.path.join(BASE, out_spec), 'w', encoding='utf-8'), ensure_ascii=False, indent=1)
print('blocks:', len(blocks), '| images:', sum(1 for b in blocks if b['type'] == 'image'),
      '| captions:', sum(1 for b in blocks if b.get('style') == 'CaptionFig'),
      '| tables:', sum(1 for b in blocks if b['type'] == 'table'),
      '| headings:', sum(1 for b in blocks if b['type'] == 'heading'))
