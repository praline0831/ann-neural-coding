# -*- coding: utf-8 -*-
"""Native PowerPoint primitives with a restrained flat palette (zero nested groups, zero theme blue/shadow).

Every slide element built here is a native PowerPoint shape, connector, native chart, or native table.
Charts remain double-click editable (Edit Data), tables are native editable cells, shapes have no <p:style>.
"""
from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_MARKER_STYLE
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, MSO_AUTO_SIZE, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

FONT_LATIN = "Times New Roman"
FONT_EA = "Microsoft YaHei"

TEAL = RGBColor(0x1F, 0x6E, 0x6C)
TEAL_DARK = RGBColor(0x15, 0x52, 0x50)
TEAL_MID = RGBColor(0x4C, 0x8D, 0x89)
TEAL_SOFT = RGBColor(0x8F, 0xC2, 0xC0)
TEAL_BG = RGBColor(0xE8, 0xF2, 0xF1)

PERSIMMON = RGBColor(0xB8, 0x56, 0x3F)
PERSIMMON_MID = RGBColor(0xD0, 0x88, 0x77)
PERSIMMON_BG = RGBColor(0xFA, 0xEF, 0xEC)

SLATE = RGBColor(0x4A, 0x5A, 0x6A)
GRAY = RGBColor(0x6B, 0x74, 0x80)
GRAY_LIGHT = RGBColor(0xB8, 0xC0, 0xC6)
BORDER = RGBColor(0xD5, 0xDD, 0xDF)
DARK = RGBColor(0x22, 0x26, 0x2A)
MUTED = RGBColor(0x4E, 0x58, 0x62)
BG_LIGHT = RGBColor(0xF4, 0xF6, 0xF7)
BG_ALT = RGBColor(0xF7, 0xF9, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)

SERIES_PALETTE = [TEAL, PERSIMMON, SLATE, TEAL_MID, PERSIMMON_MID, GRAY]

NO_STYLE_TABLE_GUID = "{2D5ABB26-0587-4C30-8999-92F81FD0307C}"


def strip_theme_style(shape):
    el = shape._element
    for tag in ("p:style",):
        for st in list(el.findall(qn(tag))):
            el.remove(st)
    try:
        shape.shadow.inherit = False
    except Exception:
        pass


def set_run_font(run, size_pt=None, bold=None, italic=None, color=None, superscript=False):
    run.font.name = FONT_LATIN
    rPr = run._r.get_or_add_rPr()
    ea = rPr.find(qn("a:ea"))
    if ea is None:
        ea = etree.SubElement(rPr, qn("a:ea"))
    ea.set("typeface", FONT_EA)
    cs = rPr.find(qn("a:cs"))
    if cs is None:
        cs = etree.SubElement(rPr, qn("a:cs"))
    cs.set("typeface", FONT_LATIN)
    if superscript:
        rPr.set("baseline", "30000")
    if size_pt is not None:
        run.font.size = Pt(size_pt)
    if bold is not None:
        run.font.bold = bold
    if italic is not None:
        run.font.italic = italic
    if color is not None:
        run.font.color.rgb = color


def new_presentation():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    cp = prs.core_properties
    authors = "李政轩、续博森、陈怡琼、许浩博、林大任"
    cp.author = authors
    cp.last_modified_by = authors
    cp.title = "像素噪声下的视觉编码与群体解码"
    cp.comments = ""
    return prs


def add_rect(slide, x, y, w, h, fill=None, line=None, line_pt=1.0):
    shp = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    strip_theme_style(shp)
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_pt)
    shp.text_frame.text = ""
    return shp


def add_oval(slide, x, y, w, h, fill=None, line=None, line_pt=1.5, rotation=0.0):
    shp = slide.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x), Inches(y), Inches(w), Inches(h))
    strip_theme_style(shp)
    if fill is None:
        shp.fill.background()
    else:
        shp.fill.solid()
        shp.fill.fore_color.rgb = fill
    if line is None:
        shp.line.fill.background()
    else:
        shp.line.color.rgb = line
        shp.line.width = Pt(line_pt)
    shp.rotation = rotation
    return shp


def add_line(slide, x1, y1, x2, y2, color=DARK, width_pt=1.5, dash=False):
    conn = slide.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    strip_theme_style(conn)
    conn.line.color.rgb = color
    conn.line.width = Pt(width_pt)
    if dash:
        ln_el = conn.line._get_or_add_ln()
        prst = ln_el.find(qn("a:prstDash"))
        if prst is None:
            prst = etree.SubElement(ln_el, qn("a:prstDash"))
        prst.set("val", "dash")
    return conn


def add_text(slide, x, y, w, h, text_or_segs, size=16, bold=False, color=DARK, align=PP_ALIGN.LEFT,
             valign=MSO_ANCHOR.TOP, italic=False, line_spacing=1.12, margin=0.02):
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    strip_theme_style(tb)
    tf = tb.text_frame
    tf.margin_left = Inches(margin)
    tf.margin_right = Inches(margin)
    tf.margin_top = Inches(margin)
    tf.margin_bottom = Inches(margin)
    tf.vertical_anchor = valign
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    p = tf.paragraphs[0]
    p.alignment = align
    p.line_spacing = line_spacing
    segs = text_or_segs if isinstance(text_or_segs, list) else [text_or_segs]
    for seg in segs:
        if isinstance(seg, str):
            r = p.add_run()
            r.text = seg
            set_run_font(r, size_pt=size, bold=bold, italic=italic, color=color)
        else:
            stext, opts = seg
            r = p.add_run()
            r.text = stext
            set_run_font(r, size_pt=opts.get("size", size), bold=opts.get("bold", bold),
                         italic=opts.get("italic", italic), color=opts.get("color", color),
                         superscript=opts.get("sup", False))
    return tb


def add_bullets(slide, x, y, w, h, items, size=14.5, color=DARK, line_spacing=1.15,
                space_after_pt=8, bullet_char="•", accent=TEAL, valign=MSO_ANCHOR.TOP):
    """items: list of strings or list of segment lists [(text, opts), ...]."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    strip_theme_style(tb)
    tf = tb.text_frame
    tf.vertical_anchor = valign
    tf.word_wrap = True
    tf.auto_size = MSO_AUTO_SIZE.NONE
    tf.margin_left = Inches(0.04)
    tf.margin_right = Inches(0.04)
    tf.margin_top = Inches(0.02)
    tf.margin_bottom = Inches(0.02)
    for idx, item in enumerate(items):
        p = tf.paragraphs[0] if idx == 0 else tf.add_paragraph()
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after_pt)
        pPr = p._p.get_or_add_pPr()
        pPr.set("marL", "228600")  # 0.25 inch hanging indent
        pPr.set("indent", "-228600")
        rb = p.add_run()
        rb.text = (bullet_char + "  ") if bullet_char else ""
        set_run_font(rb, size_pt=size, bold=True, color=accent)
        segs = item if isinstance(item, list) else [item]
        for seg in segs:
            if isinstance(seg, str):
                r = p.add_run()
                r.text = seg
                set_run_font(r, size_pt=size, color=color)
            else:
                stext, opts = seg
                r = p.add_run()
                r.text = stext
                set_run_font(r, size_pt=opts.get("size", size), bold=opts.get("bold", False),
                             italic=opts.get("italic", False), color=opts.get("color", color),
                             superscript=opts.get("sup", False))
    return tb


def add_card(slide, x, y, w, h, title=None, accent=TEAL, fill=BG_LIGHT, line_color=None):
    card = add_rect(slide, x, y, w, h, fill=fill, line=line_color, line_pt=0.8)
    add_rect(slide, x, y, 0.06, h, fill=accent)
    if title:
        add_text(slide, x + 0.18, y + 0.1, w - 0.28, 0.38, title, size=14, bold=True, color=accent)
    return card


def add_metric_box(slide, x, y, w, h, value_text, label_text, accent=TEAL, bg=BG_LIGHT, sub_text=None):
    add_rect(slide, x, y, w, h, fill=bg)
    add_rect(slide, x, y, w, 0.05, fill=accent)
    add_text(slide, x + 0.08, y + 0.09, w - 0.16, 0.56, value_text, size=26, bold=True, color=accent,
             align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.MIDDLE, margin=0.01)
    add_text(slide, x + 0.08, y + 0.67, w - 0.16, 0.55, label_text, size=12, bold=True, color=DARK,
             align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.TOP, margin=0.01)
    if sub_text:
        add_text(slide, x + 0.08, y + 1.24, w - 0.16, max(0.26, h - 1.29), sub_text, size=10, color=MUTED,
                 align=PP_ALIGN.CENTER, valign=MSO_ANCHOR.TOP, margin=0.01)


def add_chrome(slide, title, section_tag, page_num, total_pages, source_text):
    add_text(slide, 0.55, 0.2, 10.5, 0.28, section_tag, size=11, bold=True, color=TEAL)
    add_text(slide, 0.55, 0.47, 12.2, 0.55, title, size=25, bold=True, color=DARK, valign=MSO_ANCHOR.MIDDLE)
    add_rect(slide, 0.55, 1.06, 12.23, 0.012, fill=BORDER)
    add_rect(slide, 0.55, 1.055, 1.2, 0.028, fill=TEAL)
    add_rect(slide, 0.55, 7.05, 12.23, 0.01, fill=BORDER)
    add_text(slide, 0.55, 7.08, 10.8, 0.28, source_text, size=9.5, color=GRAY, valign=MSO_ANCHOR.MIDDLE)
    add_text(slide, 11.6, 7.08, 1.18, 0.28, f"{page_num} / {total_pages}", size=10, color=GRAY,
             align=PP_ALIGN.RIGHT, valign=MSO_ANCHOR.MIDDLE)


def _style_axis(axis, font_pt=10.5, num_fmt=None, min_v=None, max_v=None):
    axis.tick_labels.font.size = Pt(font_pt)
    axis.tick_labels.font.name = FONT_LATIN
    axis.format.line.color.rgb = GRAY_LIGHT
    axis.format.line.width = Pt(0.9)
    if num_fmt is not None:
        axis.tick_labels.number_format = num_fmt
        axis.tick_labels.number_format_is_linked = False
    if min_v is not None:
        axis.minimum_scale = min_v
    if max_v is not None:
        axis.maximum_scale = max_v


def _clean_graphic_frame(gf):
    el = gf._element
    for st in list(el.findall(qn("p:style"))):
        el.remove(st)


def add_line_chart(slide, x, y, w, h, categories, series_specs, y_min=None, y_max=None, y_num_fmt="0%",
                   legend=True, legend_size=10, axis_size=10.5, markers=True):
    from pptx.chart.data import CategoryChartData
    cd = CategoryChartData()
    cd.categories = [str(c) for c in categories]
    for name, vals, *_ in series_specs:
        cd.add_series(str(name), [float(v) for v in vals])
    gf = slide.shapes.add_chart(XL_CHART_TYPE.LINE_MARKERS if markers else XL_CHART_TYPE.LINE,
                                Inches(x), Inches(y), Inches(w), Inches(h), cd)
    _clean_graphic_frame(gf)
    chart = gf.chart
    chart.has_title = False
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(legend_size)
        chart.legend.font.name = FONT_LATIN
    marker_cycle = [XL_MARKER_STYLE.CIRCLE, XL_MARKER_STYLE.SQUARE, XL_MARKER_STYLE.TRIANGLE, XL_MARKER_STYLE.DIAMOND, XL_MARKER_STYLE.X]
    for idx, spec in enumerate(series_specs):
        ser = chart.series[idx]
        color = spec[2] if len(spec) > 2 and spec[2] is not None else SERIES_PALETTE[idx % len(SERIES_PALETTE)]
        dashed = spec[3] if len(spec) > 3 else False
        has_mk = markers
        if len(spec) > 4:
            has_mk = bool(spec[4])
        ser.smooth = False
        ser.format.line.color.rgb = color
        ser.format.line.width = Pt(2.2)
        if dashed:
            ln_el = ser.format.line._get_or_add_ln()
            prst = ln_el.find(qn("a:prstDash"))
            if prst is None:
                prst = etree.SubElement(ln_el, qn("a:prstDash"))
            prst.set("val", "dash")
        ser.marker.style = (marker_cycle[idx % len(marker_cycle)] if has_mk else XL_MARKER_STYLE.NONE)
        ser.marker.size = 6
        if has_mk:
            ser.marker.format.fill.solid()
            ser.marker.format.fill.fore_color.rgb = color
            ser.marker.format.line.color.rgb = color
            ser.marker.format.line.width = Pt(0.75)
    _style_axis(chart.category_axis, font_pt=axis_size)
    _style_axis(chart.value_axis, font_pt=axis_size, num_fmt=y_num_fmt, min_v=y_min, max_v=y_max)
    chart.value_axis.has_major_gridlines = True
    chart.value_axis.major_gridlines.format.line.color.rgb = RGBColor(0xE6, 0xEA, 0xEC)
    chart.value_axis.major_gridlines.format.line.width = Pt(0.75)
    return gf


def add_bar_chart(slide, x, y, w, h, categories, series_specs, y_min=0.0, y_max=None, y_num_fmt="0%",
                  legend=True, legend_size=10, axis_size=10.5, data_labels=True, label_fmt=None,
                  label_size=9.5, overlap=-12):
    from pptx.chart.data import CategoryChartData
    cd = CategoryChartData()
    cd.categories = [str(c) for c in categories]
    for name, vals, *_ in series_specs:
        cd.add_series(str(name), [float(v) for v in vals])
    gf = slide.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    _clean_graphic_frame(gf)
    chart = gf.chart
    chart.has_title = False
    chart.has_legend = legend
    if legend:
        chart.legend.position = XL_LEGEND_POSITION.BOTTOM
        chart.legend.include_in_layout = False
        chart.legend.font.size = Pt(legend_size)
        chart.legend.font.name = FONT_LATIN
    plot = chart.plots[0]
    plot.gap_width = 90
    plot.overlap = overlap
    for idx, spec in enumerate(series_specs):
        ser = chart.series[idx]
        color = spec[2] if len(spec) > 2 and spec[2] is not None else SERIES_PALETTE[idx % len(SERIES_PALETTE)]
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = color
        ser.format.line.fill.background()
        pc_list = spec[5] if len(spec) > 5 and spec[5] is not None else None
        if pc_list is not None:
            for p_idx, p_col in enumerate(pc_list):
                pt = ser.points[p_idx]
                pt.format.fill.solid()
                pt.format.fill.fore_color.rgb = p_col
                pt.format.line.fill.background()
    if data_labels:
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.number_format = label_fmt or y_num_fmt
        dl.number_format_is_linked = False
        dl.font.size = Pt(label_size)
        dl.font.name = FONT_LATIN
        dl.position = XL_LABEL_POSITION.OUTSIDE_END
    _style_axis(chart.category_axis, font_pt=axis_size)
    _style_axis(chart.value_axis, font_pt=axis_size, num_fmt=y_num_fmt, min_v=y_min, max_v=y_max)
    chart.value_axis.has_major_gridlines = True
    chart.value_axis.major_gridlines.format.line.color.rgb = RGBColor(0xE6, 0xEA, 0xEC)
    chart.value_axis.major_gridlines.format.line.width = Pt(0.75)
    return gf


def _set_cell_border_bottom(cell, color_hex="D5DDDF", width_emu=9525):
    tcPr = cell._tc.get_or_add_tcPr()
    for tag in ("a:lnB",):
        old = tcPr.find(qn(tag))
        if old is not None:
            tcPr.remove(old)
    ln = etree.SubElement(tcPr, qn("a:lnB"))
    ln.set("w", str(width_emu))
    ln.set("cap", "flat")
    ln.set("cmpd", "sng")
    ln.set("algn", "ctr")
    sf = etree.SubElement(ln, qn("a:solidFill"))
    sc = etree.SubElement(sf, qn("a:srgbClr"))
    sc.set("val", color_hex)


def add_table(slide, x, y, w, h, headers, rows, col_widths=None, font_size=11, header_size=11,
              header_fill=TEAL, highlight_rows=None, align_cols=None, row_height=None):
    nrows = len(rows) + 1
    ncols = len(headers)
    gf = slide.shapes.add_table(nrows, ncols, Inches(x), Inches(y), Inches(w), Inches(h))
    _clean_graphic_frame(gf)
    tbl = gf.table
    tblPr = tbl._tbl.tblPr
    tblPr.set("firstRow", "0")
    tblPr.set("lastRow", "0")
    tblPr.set("firstCol", "0")
    tblPr.set("lastCol", "0")
    tblPr.set("bandRow", "0")
    tblPr.set("bandCol", "0")
    for child in list(tblPr):
        if child.tag == qn("a:tableStyleId"):
            tblPr.remove(child)
    sid = etree.SubElement(tblPr, qn("a:tableStyleId"))
    sid.text = NO_STYLE_TABLE_GUID

    if col_widths is not None:
        total = sum(col_widths)
        for j, cw in enumerate(col_widths):
            tbl.columns[j].width = Inches(w * cw / total)

    rh = row_height if row_height is not None else (h / nrows)
    for i in range(nrows):
        tbl.rows[i].height = Inches(rh)

    highlight_rows = highlight_rows or {}
    for i in range(nrows):
        is_hdr = (i == 0)
        data = headers if is_hdr else rows[i - 1]
        for j in range(ncols):
            cell = tbl.cell(i, j)
            cell.margin_left = Inches(0.06)
            cell.margin_right = Inches(0.06)
            cell.margin_top = Inches(0.025)
            cell.margin_bottom = Inches(0.025)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            cell.fill.solid()
            if is_hdr:
                cell.fill.fore_color.rgb = header_fill
            elif (i - 1) in highlight_rows:
                cell.fill.fore_color.rgb = highlight_rows[i - 1]
            else:
                cell.fill.fore_color.rgb = WHITE if i % 2 == 1 else BG_ALT
            _set_cell_border_bottom(cell, "D5DDDF", 9525)
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            if align_cols and j < len(align_cols) and not is_hdr:
                p.alignment = align_cols[j]
            else:
                p.alignment = PP_ALIGN.LEFT if (j == 0 and not is_hdr) else PP_ALIGN.CENTER
            val = str(data[j])
            r = p.add_run()
            r.text = val
            set_run_font(r, size_pt=(header_size if is_hdr else font_size),
                         bold=True if is_hdr else False,
                         color=WHITE if is_hdr else DARK)
    return gf


def set_notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def add_arrow(slide, x1, y1, x2, y2, color=TEAL, width_pt=2.0):
    conn = add_line(slide, x1, y1, x2, y2, color=color, width_pt=width_pt)
    ln_el = conn.line._get_or_add_ln()
    tail = ln_el.find(qn("a:tailEnd"))
    if tail is None:
        tail = etree.SubElement(ln_el, qn("a:tailEnd"))
    tail.set("type", "triangle")
    tail.set("w", "med")
    tail.set("len", "med")
    return conn


class SlideCtx:
    """Tracks page numbers, speaker notes, and per-slide metadata automatically."""

    def __init__(self, prs, data, slide_names_labels):
        self.prs = prs
        self.D = data
        self.total_pages = slide_names_labels  # int total planned slides
        self.records = []

    def add_slide(self, title, section_tag, source_text, notes_text, speaker, duration_sec, kind="必讲"):
        page_num = len(self.records) + 1
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        add_chrome(slide, title, section_tag, page_num, self.total_pages, source_text)
        full_notes = (
            f"【建议主讲】{speaker} ｜ 【页面性质】{kind} ｜ 【建议用时】约 {duration_sec} 秒\n\n"
            + notes_text
        )
        set_notes(slide, full_notes)
        self.records.append({
            "page": page_num,
            "title": title,
            "speaker": speaker,
            "kind": kind,
            "duration_sec": duration_sec,
            "notes_chars": len(full_notes),
        })
        return slide

    def add_cover(self, notes_text, speaker, duration_sec):
        slide = self.prs.slides.add_slide(self.prs.slide_layouts[6])
        full_notes = (
            f"【建议主讲】{speaker} ｜ 【页面性质】封面必讲 ｜ 【建议用时】约 {duration_sec} 秒\n\n"
            + notes_text
        )
        set_notes(slide, full_notes)
        self.records.append({
            "page": 1, "title": "封面", "speaker": speaker, "kind": "封面",
            "duration_sec": duration_sec, "notes_chars": len(full_notes),
        })
        return slide



def fpct(v, nd=1):
    return f"{100.0 * float(v):.{nd}f}%"


def fnum(v, nd=3):
    return f"{float(v):.{nd}f}"


def fspp(v, nd=2, scale=100.0):
    return f"{scale * float(v):+.{nd}f}"


def fci(ci_pair, nd=2, scale=100.0):
    assert isinstance(ci_pair, (list, tuple)) and len(ci_pair) == 2, "fci expects [lo, hi] length 2, got %r" % (ci_pair,)
    assert float(ci_pair[0]) <= float(ci_pair[1]), "fci lower > upper bound: %r" % (ci_pair,)
    return f"[{scale * float(ci_pair[0]):.{nd}f}, {scale * float(ci_pair[1]):.{nd}f}]"
