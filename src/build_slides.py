# -*- coding: utf-8 -*-
"""Build native-editable PPTX, button-level instructions, vector PDF (optional COM), and QA report.

Usage (from repo root):
  python src/build_slides.py                 # build PPTX + instructions txt (pure python-pptx, cross-platform)
  python src/build_slides.py --verify        # read-only check that PPTX entries and txt match deterministic build
  python src/build_slides.py --export-pdf    # also run PowerPoint COM export to vector PDF, PNG QA renders, overflow checks

Design guarantees:
  * Zero nested groups, zero raster pictures (all charts/tables/shapes/ovals/lines are native editable PPT objects).
  * No default Office blue #4472C4 and no <p:style> theme shadow/effect on custom shapes.
  * Every numeric label on slides comes from result JSONs loaded at build time.
"""
import argparse
import hashlib
import io
import json
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pptx import Presentation  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE_TYPE  # noqa: E402

from slides_helpers import SlideCtx, new_presentation  # noqa: E402
import slides_group_a  # noqa: E402
import slides_group_b  # noqa: E402
import slides_group_c  # noqa: E402
from build_report import build_context  # noqa: E402

SLIDE_DIR = ROOT / "slides"
PPTX_FILENAME = "L4_Project_汇报_原生可编辑.pptx"
PDF_FILENAME = "L4_Project_汇报.pdf"
TXT_FILENAME = "改图与导出说明.txt"
QA_JSON_FILENAME = "build_qa.json"

TOTAL_SLIDES = 28


def sha256_hex(b):
    return hashlib.sha256(b).hexdigest()


def load_data():
    act = ROOT / "activations"
    mapping = {
        "meta": "meta.json", "basics": "basics_results.json", "sdt": "sdt_results.json",
        "dec": "decoding_results.json", "info": "info_results.json", "noise": "noise_results.json",
        "cs": "corr_sweep_results.json", "ino": "internal_noise_results.json",
        "rot": "rotation_results.json", "na": "noise_aug_results.json", "rob": "robustness_results.json",
        "matched": "matched_noise_results.json",
    }
    return {k: json.loads((act / fn).read_text(encoding="utf-8")) for k, fn in mapping.items()}


def build_prs_and_ctx(data):
    prs = new_presentation()
    ctx = SlideCtx(prs, data, TOTAL_SLIDES)
    slides_group_a.build_a1(ctx)
    slides_group_b.build_b(ctx)
    slides_group_c.build_c(ctx)
    assert len(prs.slides) == TOTAL_SLIDES, "Slide count mismatch: %d" % len(prs.slides)
    assert len(ctx.records) == TOTAL_SLIDES

    # Verify continuous per-member main-talk page ranges match README & instructions
    expected_ranges = {"成员 1": (1, 6), "成员 2": (7, 11), "成员 3": (12, 17), "成员 4": (18, 24)}
    for mname, (lo, hi) in expected_ranges.items():
        pages = [r["page"] for r in ctx.records if r["speaker"].startswith(mname) and r["kind"] != "Q&A 备查"]
        assert pages == list(range(lo, hi + 1)), "Main page range mismatch for %s: %s" % (mname, pages)
    return prs, ctx


def zip_entries_map(pptx_bytes):
    out = {}
    with zipfile.ZipFile(io.BytesIO(pptx_bytes), "r") as zf:
        for info in zf.infolist():
            if not info.is_dir():
                out[info.filename] = zf.read(info.filename)
    return out


def inspect_pptx_package(pptx_bytes):
    entries = zip_entries_map(pptx_bytes)
    prs = Presentation(io.BytesIO(pptx_bytes))
    n_charts, n_tables, n_groups, n_pics, n_shapes, n_text_shapes = 0, 0, 0, 0, 0, 0
    for sl in prs.slides:
        for sh in sl.shapes:
            n_shapes += 1
            if sh.shape_type == MSO_SHAPE_TYPE.GROUP:
                n_groups += 1
            elif sh.shape_type == MSO_SHAPE_TYPE.PICTURE:
                n_pics += 1
            if getattr(sh, "has_chart", False):
                n_charts += 1
            if getattr(sh, "has_table", False):
                n_tables += 1
            if getattr(sh, "has_text_frame", False) and sh.text_frame.text.strip():
                n_text_shapes += 1

    # Check forbidden default Office blue and theme style leftovers in slide/chart XML parts
    default_blue_parts = []
    style_leftover_slides = []
    for fn, blob in entries.items():
        if (fn.startswith("ppt/slides/slide") or fn.startswith("ppt/charts/chart")) and fn.endswith(".xml"):
            if b"4472C4" in blob.upper():
                default_blue_parts.append(fn)
        if fn.startswith("ppt/slides/slide") and fn.endswith(".xml"):
            # <p:style> on sp/cxnSp/graphicFrame inside our slide
            from lxml import etree
            root = etree.fromstring(blob)
            ns_p = "{http://schemas.openxmlformats.org/presentationml/2006/main}style"
            cnt_style = len(root.findall(".//" + ns_p))
            if cnt_style > 0:
                style_leftover_slides.append((fn, cnt_style))

    assert n_groups == 0, "Found nested groups in PPTX: %d" % n_groups
    assert n_pics == 0, "Found raster pictures in PPTX (expected pure native): %d" % n_pics
    assert not default_blue_parts, "Default blue #4472C4 found in parts: %s" % default_blue_parts[:5]
    assert not style_leftover_slides, "Theme <p:style> elements left on slide shapes: %s" % style_leftover_slides[:5]

    return {
        "slide_count": len(prs.slides),
        "total_shapes": n_shapes,
        "text_shapes_nonempty": n_text_shapes,
        "native_charts": n_charts,
        "native_tables": n_tables,
        "nested_groups": n_groups,
        "raster_pictures": n_pics,
        "default_blue_4472C4_parts": default_blue_parts,
        "theme_style_elements_on_slides": 0,
    }


def build_instructions_text(ctx, inv):
    main_records = [r for r in ctx.records if r["kind"] != "Q&A 备查"]
    essential_records = [r for r in main_records if r["kind"] != "可伸缩页"]
    t_total = sum(r["duration_sec"] for r in main_records)
    t_comp = sum(r["duration_sec"] for r in essential_records)

    def fmt_min(sec):
        m = int(round(sec / 60.0))
        sec_rem = int(sec) % 60
        return f"{m} 分 {sec_rem:02d} 秒（约 {sec/60.0:.1f} 分钟）"

    member_topics = {
        "成员 1": "背景问题地图、网络层级与抽样、底图互斥划分与防泄漏纪律、RQ1 编码基础",
        "成员 2": "RQ2 信号检测论（固定判据下的预测偏向、σ* 阈值、全层配对比较）与扩展 E2 连续旋转/Fisher CRB",
        "成员 3": "RQ3 线性探针、损失分解、模板 MLE、互信息与扩展 E3 噪声增强训练/表征稳定化/稳健性",
        "成员 4": "RQ4 噪声相关与几何、扩展 E1 相关强度与内部掩码、局限与总结收尾",
    }
    lines = []
    for mname in ["成员 1", "成员 2", "成员 3", "成员 4"]:
        recs = [r for r in main_records if r["speaker"].startswith(mname)]
        p_lo, p_hi = recs[0]["page"], recs[-1]["page"]
        t_m = sum(r["duration_sec"] for r in recs)
        lines.append(f"  - {mname}（姓名待填）：正讲第 {p_lo}–{p_hi} 页（共 {len(recs)} 页，建议用时约 {fmt_min(t_m)}）→ {member_topics[mname]}")
    lines.append("  交接点提示：成员 1 讲完第 6 页交成员 2（第 7 页起）；成员 2 讲完第 11 页交成员 3（第 12 页起）；成员 3 讲完第 17 页交成员 4（第 18 页起）。")

    tpl_path = ROOT / "report_src" / "改图与导出说明_template.txt"
    tpl = tpl_path.read_text(encoding="utf-8")
    replacements = {
        "{{total_slides}}": str(TOTAL_SLIDES),
        "{{main_slides}}": str(len(main_records)),
        "{{backup_slides}}": str(TOTAL_SLIDES - len(main_records)),
        "{{essential_main_slides}}": str(len(essential_records)),
        "{{total_time_str}}": fmt_min(t_total),
        "{{compressed_time_str}}": fmt_min(t_comp),
        "{{member_plan_lines}}": "\n".join(lines),
        "{{native_charts}}": str(inv["native_charts"]),
        "{{native_tables}}": str(inv["native_tables"]),
    }
    out = tpl
    for k, v in replacements.items():
        out = out.replace(k, v)
    assert "{{" not in out, "Unreplaced token in instructions txt"
    # Strip surrounding template braces or backticks none; write LF lines cleanly
    return out.replace("\r\n", "\n").strip() + "\n"


def serialize_txt(txt_str, bom=True):
    return txt_str.encode("utf-8-sig" if bom else "utf-8")


def export_with_powerpoint_com(pptx_path, pdf_path, qa_dir, expected_slides):
    """Export vector PDF and per-slide PNGs via isolated PowerPoint COM; check text overflow via PowerPoint layout engine."""
    import pythoncom
    import win32com.client

    qa_dir = Path(qa_dir)
    qa_dir.mkdir(parents=True, exist_ok=True)
    for old_png in list(qa_dir.glob("slide_*.png")):
        old_png.unlink()

    pythoncom.CoInitialize()
    app = None
    pres = None
    overflows = []
    exported_pngs = []
    try:
        app = win32com.client.DispatchEx("PowerPoint.Application")
        app.Visible = 1
        pres = app.Presentations.Open(str(pptx_path.resolve()), ReadOnly=True, WithWindow=False)
        assert pres.Slides.Count == expected_slides, "COM opened slide count %d" % pres.Slides.Count

        # Export vector PDF (FileFormat 32 = ppSaveAsPDF)
        pres.SaveAs(str(pdf_path.resolve()), 32)

        # Per-slide PNG export at 1920x1080 for visual inspection
        for i in range(1, pres.Slides.Count + 1):
            png_p = qa_dir / ("slide_%02d.png" % i)
            pres.Slides(i).Export(str(png_p), "PNG", 1920, 1080)
            exported_pngs.append(str(png_p))

        # Overflow check using PowerPoint TextFrame2 layout engine
        for i in range(1, pres.Slides.Count + 1):
            sl = pres.Slides(i)
            for j in range(1, sl.Shapes.Count + 1):
                sh = sl.Shapes(j)
                try:
                    has_tbl = bool(sh.HasTable)
                except Exception:
                    has_tbl = False
                if has_tbl:
                    n_rows = sh.Table.Rows.Count
                    for r in range(1, n_rows + 1):
                        for c in range(1, sh.Table.Columns.Count + 1):
                            cell_sh = sh.Table.Cell(r, c).Shape
                            tf = cell_sh.TextFrame2
                            txt = tf.TextRange.Text.replace("\r", " ")[:40]
                            if txt.strip():
                                bh = float(tf.TextRange.BoundHeight)
                                hh = float(cell_sh.Height) - float(tf.MarginTop) - float(tf.MarginBottom)
                                if bh > hh + 2.5:
                                    overflows.append({
                                        "slide": i, "where": f"table_cell({r},{c}) shape#{j}",
                                        "text": txt, "bound_h_pt": round(bh, 1), "box_h_pt": round(hh, 1),
                                    })
                else:
                    try:
                        has_tf = bool(sh.HasTextFrame) and bool(sh.TextFrame2.HasText)
                    except Exception:
                        has_tf = False
                    if has_tf:
                        tf = sh.TextFrame2
                        txt = tf.TextRange.Text.replace("\r", " ").replace("\v", " ")[:50]
                        bh = float(tf.TextRange.BoundHeight)
                        hh = float(sh.Height) - float(tf.MarginTop) - float(tf.MarginBottom)
                        if bh > hh + 2.5:
                            overflows.append({
                                "slide": i, "where": f"shape#{j}",
                                "text": txt, "bound_h_pt": round(bh, 1), "box_h_pt": round(hh, 1),
                            })
    finally:
        if pres is not None:
            try:
                pres.Close()
            except Exception:
                pass
        if app is not None:
            try:
                app.Quit()
            except Exception:
                pass
        pythoncom.CoUninitialize()

    # Verify exported PDF structure and vector text with PyMuPDF
    import pymupdf
    doc = pymupdf.open(str(pdf_path))
    pdf_pages = len(doc)
    pdf_text_chars = sum(len(p.get_text("text")) for p in doc)
    pdf_image_objs = sum(len(p.get_images()) for p in doc)
    fonts_sample = []
    if pdf_pages > 0:
        for f in doc[0].get_fonts(full=True)[:8]:
            # tuple: (xref, ext, type, basefont, name, encoding, ...) -> ext non-empty means embedded font file present
            fonts_sample.append({"ext": f[1], "type": f[2], "basefont": f[3]})
    doc.close()

    return {
        "pdf_path": str(pdf_path),
        "pdf_pages": pdf_pages,
        "pdf_text_chars_extracted": pdf_text_chars,
        "pdf_raster_image_objects": pdf_image_objs,
        "pdf_first_page_fonts_sample": fonts_sample,
        "qa_png_dir": str(qa_dir),
        "qa_png_count": len(exported_pngs),
        "overflow_count": len(overflows),
        "overflows": overflows,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verify", action="store_true", help="Read-only check that PPTX XML/zip entries and txt match deterministic generation")
    ap.add_argument("--export-pdf", action="store_true", help="Also export vector PDF and QA PNGs via PowerPoint COM and run overflow/PDF checks")
    ap.add_argument("--qa-dir", default=None, help="Directory for QA PNG renders (default: system temp/ann_neuro_pptx_qa)")
    args = ap.parse_args()

    build_context(ROOT / "activations", ROOT)
    data = load_data()
    prs, ctx = build_prs_and_ctx(data)

    buf = io.BytesIO()
    prs.save(buf)
    pptx_bytes = buf.getvalue()
    inv = inspect_pptx_package(pptx_bytes)
    txt_str = build_instructions_text(ctx, inv)
    txt_bytes = serialize_txt(txt_str, bom=True)

    pptx_path = SLIDE_DIR / PPTX_FILENAME
    txt_path = SLIDE_DIR / TXT_FILENAME
    pdf_path = SLIDE_DIR / PDF_FILENAME

    if args.verify:
        assert pptx_path.exists() and txt_path.exists(), "Missing PPTX or TXT to verify"
        expected_entries = zip_entries_map(pptx_bytes)
        actual_entries = zip_entries_map(pptx_path.read_bytes())
        assert expected_entries.keys() == actual_entries.keys(), "Zip entry names differ in PPTX"

        def xlsx_content_map(raw_bytes):
            with zipfile.ZipFile(io.BytesIO(raw_bytes), "r") as xz:
                return {n: xz.read(n) for n in xz.namelist() if not n.startswith("docProps/")}

        diff_parts = []
        for k in expected_entries:
            if k.endswith(".xlsx") and k.startswith("ppt/embeddings/"):
                if xlsx_content_map(expected_entries[k]) != xlsx_content_map(actual_entries[k]):
                    diff_parts.append(k + " (inner worksheet content)")
            elif expected_entries[k] != actual_entries[k]:
                diff_parts.append(k)
        assert not diff_parts, "PPTX content differs from deterministic rebuild: %s" % diff_parts[:8]
        assert txt_path.read_bytes() == txt_bytes, "Instructions txt differs from deterministic rebuild"
        print("VERIFY SLIDES PASSED: all %d PPTX zip entries identical, instructions txt identical, native_charts=%d, native_tables=%d, groups=0, pictures=0."
              % (len(expected_entries), inv["native_charts"], inv["native_tables"]))
        return

    SLIDE_DIR.mkdir(parents=True, exist_ok=True)
    pptx_path.write_bytes(pptx_bytes)
    txt_path.write_bytes(txt_bytes)
    print("Wrote %s (%d bytes, sha256=%s)" % (pptx_path, len(pptx_bytes), sha256_hex(pptx_bytes)))
    print("Wrote %s (%d bytes)" % (txt_path, len(txt_path.read_bytes())))
    print("Native inventory:", inv)

    qa = {
        "pptx_filename": PPTX_FILENAME,
        "pptx_sha256": sha256_hex(pptx_bytes),
        "pptx_bytes": len(pptx_bytes),
        "native_inventory": inv,
        "slides_plan": ctx.records,
        "com_export": None,
    }

    if args.export_pdf:
        qa_dir = Path(args.qa_dir) if args.qa_dir else (Path(tempfile.gettempdir()) / "ann_neuro_pptx_qa")
        com_stats = export_with_powerpoint_com(pptx_path, pdf_path, qa_dir, TOTAL_SLIDES)
        qa["com_export"] = com_stats
        assert com_stats["pdf_pages"] == TOTAL_SLIDES, "PDF page count mismatch: %s" % com_stats["pdf_pages"]
        assert com_stats["pdf_text_chars_extracted"] > 8000, "PDF lacks real text (not vector?)"
        assert com_stats["qa_png_count"] == TOTAL_SLIDES, "QA PNG export incomplete"
        pdf_bytes = pdf_path.read_bytes()
        qa["pdf_sha256"] = sha256_hex(pdf_bytes)
        qa["pdf_bytes"] = len(pdf_bytes)
        print("COM PDF exported: %s (%d bytes, pages=%d, text_chars=%d, raster_images_in_pdf=%d)" % (
            pdf_path, len(pdf_bytes), com_stats["pdf_pages"], com_stats["pdf_text_chars_extracted"], com_stats["pdf_raster_image_objects"]))
        print("PowerPoint overflow check: %d overflowing items (details in build_qa.json)" % com_stats["overflow_count"])
        for ov in com_stats["overflows"][:30]:
            print("   OVERFLOW:", ov)
        print("QA PNG renders saved to: %s (%d files)" % (qa_dir, com_stats["qa_png_count"]))

    (SLIDE_DIR / QA_JSON_FILENAME).write_bytes((json.dumps(qa, ensure_ascii=False, indent=2) + "\n").encode("utf-8"))
    print("Wrote QA summary: %s" % (SLIDE_DIR / QA_JSON_FILENAME))


if __name__ == "__main__":
    main()
