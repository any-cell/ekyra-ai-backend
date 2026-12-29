"""Turns an answer (Markdown) into a PDF, Word or Excel file. main.py runs this as a
separate program with a time and memory limit, so a strange text can only stop itself."""
import io
import os
import re
import sys
from pathlib import Path

from markdown_it import MarkdownIt

FONTS = Path(__file__).with_name("fonts")
# The letters of each Indian script, and the font that can draw them.
SCRIPTS = {
    "Devanagari": (0x0900, 0x097F), "Bengali": (0x0980, 0x09FF), "Gurmukhi": (0x0A00, 0x0A7F),
    "Gujarati": (0x0A80, 0x0AFF), "Tamil": (0x0B80, 0x0BFF), "Telugu": (0x0C00, 0x0C7F),
    "Kannada": (0x0C80, 0x0CFF), "Malayalam": (0x0D00, 0x0D7F),
}
EMOJI = re.compile("[\U0001F000-\U0001FAFF\u2600-\u27BF\u2B00-\u2BFF\uFE0F\u20E3] ?")
# Not allowed inside Word and Excel files
CONTROL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\ud800-\udfff\ufffe\uffff]")
ANSWERS = re.compile(r"\W*answer key", re.I)  # starts on a new page, so a teacher can print without it


class CannotWrite(Exception):
    """The text has letters that our PDF fonts don't have."""


# ── READ THE ANSWER ──────────────────────────────────────────
def runs(inline) -> list:
    """[(text, bold, italic)] of one line of Markdown"""
    out, bold, italic, link = [], 0, 0, ""
    for t in inline.children or []:
        if t.type == "strong_open": bold += 1
        elif t.type == "strong_close": bold -= 1
        elif t.type == "em_open": italic += 1
        elif t.type == "em_close": italic -= 1
        elif t.type == "link_open": link, start = t.attrGet("href") or "", len(out)
        elif t.type == "link_close":
            if link.startswith("http") and link not in "".join(r[0] for r in out[start:]):
                out.append((f" ({link})", False, False))
        elif t.type in ("softbreak", "hardbreak"): out.append(("\n", False, False))
        elif t.type in ("text", "code_inline"):
            if t.content:
                out.append((re.sub(r"<br\s*/?>", "\n", t.content), bold > 0, italic > 0))
    return out


def blocks(text: str) -> list:
    """("heading", level, runs), ("line", depth, marker, runs), ("table", rows), ("code", text) or ("rule",)"""
    out, lists, marker, rows, quote, heading = [], [], "", None, 0, 0
    for t in MarkdownIt("commonmark", {"html": False}).enable("table").parse(text):
        if t.type == "heading_open": heading = int(t.tag[1])
        elif t.type == "bullet_list_open": lists.append(None)
        elif t.type == "ordered_list_open": lists.append(int(t.attrGet("start") or 1))
        elif t.type in ("bullet_list_close", "ordered_list_close"): lists.pop()
        elif t.type == "list_item_open":
            if lists[-1] is None:
                marker = "•"
            else:
                marker = f"{lists[-1]}{t.markup or '.'}"
                lists[-1] += 1
        elif t.type == "blockquote_open": quote += 1
        elif t.type == "blockquote_close": quote -= 1
        elif t.type == "table_open": rows = []
        elif t.type == "tr_open": rows.append([])
        elif t.type == "table_close":
            out.append(("table", rows))
            rows = None
        elif t.type == "inline":
            if rows is not None: rows[-1].append(runs(t))
            elif heading:
                out.append(("heading", heading, runs(t)))
                heading = 0
            else:
                out.append(("line", len(lists) + quote, marker, runs(t)))
                marker = ""
        elif t.type in ("fence", "code_block"): out.append(("code", t.content.rstrip("\n")))
        elif t.type == "hr": out.append(("rule",))
    return out


def plain(cell: list) -> str:
    return "".join(r[0] for r in cell).strip()


# ── PDF ──────────────────────────────────────────────────────
def make_pdf(doc: list, text: str) -> bytes:
    from fpdf import FPDF
    from fpdf.fonts import FontFace

    pdf = FPDF(format="A4")
    pdf.set_margins(18, 18, 18)
    pdf.set_auto_page_break(True, 18)
    used = ["NotoSans"] + [f"NotoSans{name}" for name, (a, b) in SCRIPTS.items()
                           if any(a <= ord(c) <= b for c in text)]
    for font in used:
        for style, file in (("", "Regular"), ("B", "Bold")):
            pdf.add_font(font, style, str(FONTS / f"{font}-{file}.ttf"))
    known = set().union(*(pdf.fonts[f.lower()].cmap for f in used))
    letters = [c for c in text if c.isalpha()]
    if sum(ord(c) not in known for c in letters) > len(letters) * 0.02:
        raise CannotWrite()
    main = "NotoSans"
    pdf.set_fallback_fonts([f for f in used if f != main], exact_match=True)
    pdf.set_text_shaping(True)
    pdf.add_page()

    def font(size, bold=False):
        pdf.set_font(main, "B" if bold else "", size)

    def ok(s):
        return "".join(c for c in s if c == "\n" or ord(c) in known)

    def write(parts, size, height, bold=False):
        for s, b, _ in parts:
            font(size, bold or b)
            pdf.write(height, ok(s))
        pdf.ln(height)

    left = pdf.l_margin
    for i, block in enumerate(doc):
        kind = block[0]
        if kind == "heading":
            size = {1: 17, 2: 14, 3: 12.5}.get(block[1], 11.5)
            if ANSWERS.match(plain(block[2])) and i:
                pdf.add_page()
            elif pdf.get_y() > pdf.h - 45:
                pdf.add_page()  # never leave a heading alone at the bottom
            elif i:
                pdf.ln(3)
            write(block[2], size, size * 0.55, True)
            pdf.ln(1.5)
        elif kind == "line":
            _, depth, marker, parts = block
            pdf.set_x(left)
            indent = left + 7 * depth
            if marker:
                font(11)
                pdf.set_x(indent - 6.5)
                pdf.cell(6.5, 6, marker)
            pdf.set_left_margin(indent)
            pdf.set_x(indent)
            write(parts, 11, 6)
            pdf.set_left_margin(left)
            pdf.set_x(left)
            pdf.ln(0.8 if depth else 2.2)
        elif kind == "code":
            font(10)
            pdf.set_fill_color(243, 243, 243)
            pdf.multi_cell(0, 5.5, ok(block[1]), fill=True, align="L", new_x="LMARGIN", new_y="NEXT")
            pdf.ln(2.5)
        elif kind == "rule":
            pdf.ln(1)
            pdf.set_draw_color(190)
            pdf.line(left, pdf.get_y(), pdf.w - left, pdf.get_y())
            pdf.ln(3)
        elif kind == "table":
            pdf.ln(1.5)
            rows = block[1]
            size = 10 if len(rows[0]) <= 5 else 8.5
            font(size)
            pdf.set_draw_color(170)
            widths = [min(40, max(6, *(max(map(len, plain(r[c]).split("\n"))) for r in rows if c < len(r))))
                      for c in range(len(rows[0]))]
            with pdf.table(col_widths=widths, line_height=size * 0.55, padding=1.2, text_align="LEFT",
                           headings_style=FontFace(emphasis="BOLD", fill_color=(236, 236, 236))) as table:
                for r in rows:
                    row = table.row()
                    for cell in r:
                        bold = bool(cell) and all(b or not s.strip() for s, b, _ in cell)
                        row.cell(ok(plain(cell)), style=FontFace(emphasis="BOLD") if bold else None)
            pdf.ln(4)
    return bytes(pdf.output())


# ── WORD ─────────────────────────────────────────────────────
def make_docx(doc: list) -> bytes:
    import docx
    from docx.enum.table import WD_TABLE_ALIGNMENT
    from docx.oxml import OxmlElement
    from docx.oxml.ns import qn
    from docx.shared import Cm, Pt, RGBColor

    word = docx.Document()
    page = word.sections[0]
    page.page_width, page.page_height = Cm(21), Cm(29.7)
    page.left_margin = page.right_margin = page.top_margin = page.bottom_margin = Cm(2)
    style = word.styles["Normal"]
    style.font.name, style.font.size = "Calibri", Pt(11)
    # Word uses the "cs" font and size for Hindi, Marathi and other Indian scripts.
    fonts = style.element.rPr.rFonts
    fonts.set(qn("w:cs"), "Nirmala UI")
    size_cs = OxmlElement("w:szCs")
    size_cs.set(qn("w:val"), "22")
    style.element.rPr.append(size_cs)

    def write(p, parts, bold=False, size=None):
        for s, b, italic in parts:
            r = p.add_run(s)  # "\n" becomes a line break
            r.bold, r.italic = bold or b or None, italic or None
            if bold or b:
                r.font.cs_bold = True
            if size:
                r.font.size = Pt(size)
                cs = OxmlElement("w:szCs")
                cs.set(qn("w:val"), str(int(size * 2)))
                r._r.rPr.append(cs)

    for i, block in enumerate(doc):
        kind = block[0]
        if kind == "heading":
            p = word.add_heading(level=min(block[1], 4))
            p.paragraph_format.space_before, p.paragraph_format.space_after = Pt(10 if i else 0), Pt(4)
            p.paragraph_format.page_break_before = bool(i and ANSWERS.match(plain(block[2])))
            write(p, block[2], True, {1: 17, 2: 14, 3: 12.5}.get(block[1], 11.5))
            for r in p.runs:
                r.font.name, r.font.color.rgb = "Calibri", RGBColor(0, 0, 0)
                r._r.rPr.rFonts.set(qn("w:cs"), "Nirmala UI")
        elif kind == "line":
            _, depth, marker, parts = block
            p = word.add_paragraph()
            p.paragraph_format.space_after = Pt(3 if depth else 7)
            if depth:
                p.paragraph_format.left_indent = Cm(0.8 * depth)
            if marker:
                p.paragraph_format.first_line_indent = Cm(-0.7)
                p.paragraph_format.tab_stops.add_tab_stop(Cm(0.8 * depth))
                p.add_run(marker + "\t")
            write(p, parts)
        elif kind == "code":
            r = word.add_paragraph().add_run(block[1])
            r.font.name = "Consolas"
        elif kind == "rule":
            p = word.add_paragraph()
            line = OxmlElement("w:pBdr")
            bottom = OxmlElement("w:bottom")
            for k, v in (("val", "single"), ("sz", "6"), ("space", "1"), ("color", "BBBBBB")):
                bottom.set(qn(f"w:{k}"), v)
            line.append(bottom)
            p._p.get_or_add_pPr().append(line)
        elif kind == "table":
            rows = block[1]
            table = word.add_table(rows=0, cols=len(rows[0]), style="Table Grid")
            table.alignment = WD_TABLE_ALIGNMENT.CENTER
            for n, r in enumerate(rows):
                for cell, parts in zip(table.add_row().cells, r):
                    write(cell.paragraphs[0], parts, n == 0)
            word.add_paragraph()
    out = io.BytesIO()
    word.save(out)
    return out.getvalue()


# ── EXCEL ────────────────────────────────────────────────────
NUMBER = re.compile(r"(-?)\s*(₹|Rs\.?|INR)?\s*(-?)(\d[\d,]*(?:\.\d+)?)\s*(%|/-)?", re.I)

def value_of(s: str):
    """(value, format): real numbers can be added up in Excel; the rest stays text."""
    m = NUMBER.fullmatch(s) if len(s) <= 40 else None  # a very long cell would take minutes to check
    if not m:
        return s, None
    digits = m[4].replace(",", "")
    whole = digits.split(".")[0]
    if len(whole) > 11 or (len(whole) > 1 and whole[0] == "0") or (len(whole) == 10 and "," not in m[4] and not m[2]):
        return s, None  # a phone, bill or account number
    n = float(digits) if "." in digits else int(digits)
    if m[1] or m[3]:
        n = -n
    if m[5] == "%":
        return n / 100, "0.##%" if "." in digits else "0%"
    if m[2] or m[5] or "," in m[4] or "." in digits:
        return n, "#,##0.00" if "." in digits else "#,##0"
    return n, None


def make_xlsx(doc: list) -> bytes:
    from openpyxl import Workbook
    from openpyxl.styles import Alignment, Font, PatternFill
    from openpyxl.utils import get_column_letter

    book = Workbook()
    book.remove(book.active)
    grey = PatternFill("solid", fgColor="E9E9E9")

    def put(sheet, row, col, s, bold=False):
        if not s:
            return
        value, fmt = value_of(s)
        cell = sheet.cell(row, col, value)
        if isinstance(value, str):
            cell.data_type = "s"  # always text, so nothing in an answer can run as a formula
            cell.quotePrefix = value[:1] in ("=", "+", "-", "@")
        if fmt:
            cell.number_format = fmt
        cell.font = Font(bold=bold)
        cell.alignment = Alignment(wrap_text=True, vertical="top")

    heading, others, names = "", [], set()
    for block in doc:
        if block[0] == "table":
            name = (re.sub(r"[\[\]:*?/\\']", " ", heading).strip() or "Table")[:26].strip()
            title, n = name, 2
            while title.lower() in names:
                title, n = f"{name} {n}", n + 1
            names.add(title.lower())
            sheet = book.create_sheet(title)
            for r, row in enumerate(block[1], 1):
                for c, cell in enumerate(row, 1):
                    put(sheet, r, c, plain(cell), r == 1 or (bool(cell) and all(b for _, b, _ in cell)))
                    if r == 1:
                        sheet.cell(r, c).fill = grey
            for c in range(1, len(block[1][0]) + 1):
                longest = max(len(plain(r[c - 1])) for r in block[1] if c <= len(r))
                sheet.column_dimensions[get_column_letter(c)].width = min(45, max(10, longest + 3))
            sheet.freeze_panes = "A2"
            heading = ""
        elif block[0] == "heading":
            heading = plain(block[2])
            others.append((heading, True))
        elif block[0] == "line":
            others.append((f"{block[2]} {plain(block[3])}".strip(), False))
        elif block[0] == "code":
            others.append((block[1], False))
    if others or not book.sheetnames:
        sheet = book.create_sheet("Notes" if "notes" not in names else "Other notes")
        sheet.column_dimensions["A"].width = 90
        for r, (s, bold) in enumerate(others, 1):
            put(sheet, r, 1, s, bold)
    out = io.BytesIO()
    book.save(out)
    return out.getvalue()


def make(kind: str, text: str) -> bytes:
    text = EMOJI.sub("", CONTROL.sub("", text))
    doc = blocks(text)
    return make_pdf(doc, text) if kind == "pdf" else make_docx(doc) if kind == "docx" else make_xlsx(doc)


if __name__ == "__main__":
    try:
        import resource  # Linux only, so local tests on Windows run without these limits
        resource.setrlimit(resource.RLIMIT_AS, (400 << 20, 400 << 20))
        resource.setrlimit(resource.RLIMIT_CPU, (15, 15))
        os.nice(10)  # chats go first when the processor is busy
    except ImportError:
        pass
    try:
        sys.stdout.buffer.write(make(sys.argv[1], sys.stdin.buffer.read().decode("utf-8")))
    except CannotWrite:
        sys.exit(3)
