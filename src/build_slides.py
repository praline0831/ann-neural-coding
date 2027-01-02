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
import re
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pptx import Presentation  # noqa: E402
from pptx.enum.shapes import MSO_SHAPE_TYPE  # noqa: E402

from slides_helpers import SlideCtx, new_presentation, set_notes  # noqa: E402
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
GROUP_MEMBERS = ["李政轩", "续博森", "陈怡琼", "许浩博", "林大任"]

# 15:48-16:00 online slot (12 min), mainly one speaker:
# main talk = cover + 10 body slides at pages 1..11; remaining 13 main slides -> pages 12..24
# (supplementary); original 4 Q&A backup slides stay at pages 25..28.
MAIN_ORIG_PAGES = [1, 2, 3, 5, 8, 12, 14, 15, 19, 23, 24]
MAIN_SLIDE_COUNT = len(MAIN_ORIG_PAGES)

# orig_page -> (duration_sec, kind, single-speaker notes script)
MAIN_TALK_SPEC = {
    1: (30, "封面",
        "各位老师、同学好，我是林大任。今天由我代表小组汇报，题目是《像素噪声下的视觉编码与群体解码》，"
        "这项工作由李政轩、续博森、陈怡琼、许浩博和我五位同学共同完成。"
        "我们关心的问题是：同一张图加噪声后网络答错了，它内部神经元里还剩多少分类信息？"),
    2: (50, "必讲",
        "我们的问题参照 Britten 的经典实验：猕猴运动皮层单神经元阈值接近行为阈值。"
        "那么在人工网络里，单个单元和网络整体谁更抗噪？右边是四个主要结论的预览："
        "第一，深层单元类别偏好更集中，但单点涨落大；第二，信号检测阈值上网络的点估计高于代表单元；"
        "第三，带噪重拟合线性探针能找回不少正确率；第四，打乱群体试次后，固定读出和重训读出的表现走向相反。"
        "下面按这个顺序展开。"),
    3: (50, "必讲",
        "实验对象是在 CIFAR-10 上预训练的 ResNet-20，权重固定。"
        "我们把卷积层一个通道在一个空间位置上的激活当作一个神经元的放电率，在各层固定抽取 512 个单元；"
        "另一路把最后一层卷积做全局空间平均，得到 64 个 pool 特征。每张底图在不同噪声下重复呈现作为试次。"
        "为避免数据泄漏，测试底图切成互不重叠的池：二选一用半 A 选单元、学判据，半 B 独立评估；"
        "十分类重拟合用按底图分组的交叉验证。具体分组图放在后面的补充备查页，答疑时可以翻看。"),
    5: (50, "必讲",
        "先看编码端。深青柱是类均值稀疏度，柿色柱是单图零激活比例。"
        "随深度增加，类别偏好明显变集中：layer3 稀疏度中位数升到 0.471，pool 到 0.5；"
        "但单图零激活比例在 layer3 是 36.9%，没有同步上升。补充一个相对变异指标："
        "看试次间变异系数平方 CV²，layer3 单点中位约 1.13，空间平均后的 pool 降到约 0.25，"
        "说明空间汇聚压低了相对涨落。"),
    8: (65, "必讲",
        "再看信号检测论下的抗噪阈值。这里把猫狗二选一正确率降到 75% 时的噪声强度记为 σ*，越大越耐噪；"
        "判据在半 A 学习、在半 B 测试，区间来自按底图的 jackknife。"
        "网络 margin 的 σ* 是 0.0627，半 A 选出的高 AUC 代表单元 #165 是 0.0470，网络点估计更高。"
        "要注意默认判据会移动：不校准判据时，网络判猫比例随噪声先升后降，会混入预测偏向；"
        "而在同一类别对上比较，多数可测单元的阈值其实低于网络，这部分配对图在补充页里。"),
    12: (60, "必讲",
         "第三个问题是群体里能读出多少信息。我们看 pool 特征的十分类准确率："
         "深青实线是原始网络 logits，灰色虚线是冻结网络、只用干净图拟合的固定探针，柿色实线是带噪重拟合探针。"
         "在 σ=0.1 时，原始网络正确率约 20.3%，干净固定探针也基本失效，"
         "但带噪重拟合探针回到 46.2%，比网络高 25.86 个百分点。"
         "这说明高噪声下信息没有完全消失，很大程度是读出失配；但 46.2% 仍明显低于低噪声水平。"),
    14: (45, "可伸缩页",
         "互信息提供了独立证据。左图显示加噪后单元互信息明显下降，pool 中位数从 0.527 降到 0.102 bit；"
         "但右表把 4 个单元的响应编码成二值组合，pool 四单元组合的类别互信息均值约 0.27 bit，"
         "而按整张底图交换标签的置换均值只有约 0.01 bit，999 次置换并做多重校正后仍然显著。"
         "这一页是可伸缩内容，时间紧可以只讲这一句结论。"),
    15: (65, "必讲",
         "前面都是固定权重下做分析，这个扩展直接改训练分布，看网络本身能不能学会抗噪。"
         "每个随机种子训练一对 ResNet-20，共享初始化和数据划分，一组干净训练、一组训练时加像素噪声，各训 160 轮，共三个种子。"
         "结果很关键：在 σ=0.1 时，干净训练组正确率是 26.23%，噪声增强组达到 86.93%，平均高出 60.70 个百分点，"
         "而干净测试集上只差 1.65 个百分点，几乎没有牺牲干净精度。"
         "探针分析还显示增强后固定探针与重拟合探针的差距明显缩小，说明表征本身变得更稳健，相关曲线在补充页。"),
    19: (60, "必讲",
         "第四组分析看噪声相关。我们把 pool 各通道的试次独立打乱、破坏通道间的同步涨落，比较三种读出：原始组、"
         "固定解码器在打乱测试集上的表现、以及打乱后重新训练的解码器。"
         "N=64 时，固定读出比原始组低了 17.84 个百分点；但打乱后重训的解码器反而比原始组高 4.79 个百分点。"
         "这说明固定权重原本依赖了部分同步噪声结构，而重训线性分类器在去除同步涨落后更容易分。"
         "所以固定读出的下降不能直接当成几何方向上的证据，几何示意放在补充页。"),
    23: (30, "可伸缩页",
         "研究边界如实说明四点：卷积层各抽了 512 个单元；旋转实验用了 20 张底图；"
         "掩码组和像素噪声组的变异程度还没完全对齐；训练重复只有三个种子，且共用同一套数据划分。"
         "因此结论主要在本实验设定内成立。这一页时间紧也可以一句带过。"),
    24: (50, "总结必讲",
         "最后总结三点。第一，抗噪阈值取决于比较口径和判据校准，不能简单说单神经元一定接近网络行为。"
         "第二，高噪声下群体仍保留可线性读出的类别信息，试次打乱的效果取决于解码器是否重训。"
         "第三，训练分布非常关键：同样的网络结构，加入像素噪声增强训练就能把 σ=0.1 的正确率从约 26% 提到约 87%，"
         "说明网络对像素噪声的脆弱主要来自训练分布没覆盖，而不是架构学不会。"
         "我的汇报到此结束，感谢各位老师同学，欢迎提问。"),
}


def sha256_hex(b):
    return hashlib.sha256(b).hexdigest()


def load_data():
    act = ROOT / "activations"
    mapping = {
        "meta": "meta.json", "basics": "basics_results.json", "sdt": "sdt_results.json",
        "dec": "decoding_results.json", "info": "info_results.json", "noise": "noise_results.json",
        "cs": "corr_sweep_results.json", "ino": "internal_noise_results.json",
        "rot": "rotation_results.json", "na": "noise_aug_results.json", "rob": "robustness_results.json",
        "matched": "matched_seed_summary.json",
    }
    return {k: json.loads((act / fn).read_text(encoding="utf-8")) for k, fn in mapping.items()}


def _set_text_keep_style(shape, new_text):
    para = shape.text_frame.paragraphs[0]
    runs = para.runs
    assert runs, "Text shape has no runs"
    runs[0].text = new_text
    for extra in runs[1:]:
        extra.text = ""


def build_prs_and_ctx(data):
    prs = new_presentation()
    ctx = SlideCtx(prs, data, TOTAL_SLIDES)
    slides_group_a.build_a1(ctx)
    slides_group_b.build_b(ctx)
    slides_group_c.build_c(ctx)
    assert len(prs.slides) == TOTAL_SLIDES, "Slide count mismatch: %d" % len(prs.slides)
    assert len(ctx.records) == TOTAL_SLIDES

    orig_bodies = []
    for sl in prs.slides:
        txt = sl.notes_slide.notes_text_frame.text
        orig_bodies.append(txt.split("\n\n", 1)[1] if "\n\n" in txt else txt)

    skipped_main = [p for p in range(1, 25) if p not in MAIN_ORIG_PAGES]
    order_orig_pages = list(MAIN_ORIG_PAGES) + skipped_main + [25, 26, 27, 28]
    assert sorted(order_orig_pages) == list(range(1, TOTAL_SLIDES + 1))

    sldIdLst = prs.slides._sldIdLst
    sldIds = list(sldIdLst)
    for sid in sldIds:
        sldIdLst.remove(sid)
    for orig_p in order_orig_pages:
        sldIdLst.append(sldIds[orig_p - 1])

    ctx.records = [ctx.records[orig_p - 1] for orig_p in order_orig_pages]

    for new_page, (sl, rec, orig_p) in enumerate(zip(prs.slides, ctx.records, order_orig_pages), 1):
        assert rec["page"] == orig_p
        for sh in sl.shapes:
            if getattr(sh, "has_text_frame", False) and re.fullmatch(r"\d+\s*/\s*\d+", sh.text_frame.text.strip()):
                _set_text_keep_style(sh, f"{new_page} / {TOTAL_SLIDES}")
                break

        if new_page <= MAIN_SLIDE_COUNT:
            assert orig_p == MAIN_ORIG_PAGES[new_page - 1]
            duration_sec, kind, script = MAIN_TALK_SPEC[orig_p]
            notes = f"【页面性质】{kind} ｜ 【建议用时】约 {duration_sec} 秒（正讲第 {new_page}/{MAIN_SLIDE_COUNT} 页）\n\n{script}"
            if new_page == MAIN_SLIDE_COUNT:
                notes += (
                    f"\n\n【翻页提示】正讲到第 {MAIN_SLIDE_COUNT} 页结束，讲完后停在当前页（或结束放映）；"
                    f"第 {MAIN_SLIDE_COUNT + 1}–{TOTAL_SLIDES} 页为补充与备查材料，答疑时按需跳转，正讲中不要翻过去。"
                )
            speaker = "单人汇报"
        else:
            duration_sec = 0
            kind = "Q&A 备查" if orig_p >= 25 else "补充备查"
            notes = f"【页面性质】{kind}（正讲跳过，答疑或课后查阅用，不计入汇报用时）\n\n{orig_bodies[orig_p - 1]}"
            speaker = "备查"

        set_notes(sl, notes)
        rec.update({
            "page": new_page,
            "speaker": speaker,
            "kind": kind,
            "duration_sec": duration_sec,
            "notes_chars": len(notes),
        })

    t_main = sum(r["duration_sec"] for r in ctx.records if r["page"] <= MAIN_SLIDE_COUNT)
    assert t_main == 555, "Main talk duration changed; sync README/instructions text: %d sec" % t_main
    for r in ctx.records:
        if r["page"] <= MAIN_SLIDE_COUNT:
            script = MAIN_TALK_SPEC[MAIN_ORIG_PAGES[r["page"] - 1]][2]
            units = (len(re.findall(r"[\u4e00-\u9fff]", script))
                     + 2.5 * len(re.findall(r"[A-Za-z0-9]+(?:[.\-][A-Za-z0-9]+)*", script))
                     + 0.5 * len(re.findall(r"[σ%#−≈→]", script)))
            rate = units / max(r["duration_sec"], 1)
            assert rate <= 4.0, "Script too long for %ds on main page %d (%.2f syllables/s)" % (r["duration_sec"], r["page"], rate)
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
    main_records = [r for r in ctx.records if r["page"] <= MAIN_SLIDE_COUNT]
    essential_records = [r for r in main_records if r["kind"] != "可伸缩页"]
    backup_records = [r for r in ctx.records if r["page"] > MAIN_SLIDE_COUNT]
    t_total = sum(r["duration_sec"] for r in main_records)
    t_comp = sum(r["duration_sec"] for r in essential_records)

    def fmt_min(sec):
        m = int(sec) // 60
        sec_rem = int(sec) % 60
        return f"{m} 分 {sec_rem:02d} 秒"

    flex_pages = [r["page"] for r in main_records if r["kind"] == "可伸缩页"]
    supp_pages = [r["page"] for r in backup_records if r["kind"] == "补充备查"]
    qa_pages = [r["page"] for r in backup_records if r["kind"] == "Q&A 备查"]
    assert supp_pages == list(range(MAIN_SLIDE_COUNT + 1, min(qa_pages))) and qa_pages == list(range(min(qa_pages), TOTAL_SLIDES + 1))

    lines = [f"  封面署名（不分先后）：{'、'.join(GROUP_MEMBERS)}"]
    lines.append("  汇报形式：线上汇报（15:48–16:00，共 12 分钟），汇报人：林大任。")
    lines.append(f"  正讲清单（共 {len(main_records)} 页，第 1–{MAIN_SLIDE_COUNT} 页，建议用时合计 {fmt_min(t_total)}）：")
    for r in main_records:
        tag = "（可整页跳过）" if r["kind"] == "可伸缩页" else ""
        lines.append(f"    第 {r['page']:2d} 页  {r['title']}  [{r['kind']}{tag}，约 {r['duration_sec']} 秒]")
    lines.append(f"  补充结果页：第 {min(supp_pages)}–{max(supp_pages)} 页（原正讲的其余 13 页，正讲不翻，答疑按主题跳转）。")
    lines.append(f"  Q&A 备查页：第 {min(qa_pages)}–{max(qa_pages)} 页（AUC/d′、模板解码全表、噪声协方差探针、信息上界）。")

    jump_targets = [
        ("底图分组与半 A/半 B 划分", "底图分组"),
        ("pool CV² 与空间汇聚", "空间平均后的 pool"),
        ("判猫比例先升后降（默认判据）", "猫狗二选一"),
        ("单元 vs 网络阈值同类别对比较", "在相同类别对上"),
        ("连续旋转调谐与 Fisher/CRB 框架", "从离散判别走向连续估计"),
        ("角度解码误差与 CRB 下界", "角度解码误差"),
        ("模板解码与泊松 −f 项", "模板解码  ｜"),
        ("固定与重拟合探针差距缩小", "噪声增强后"),
        ("稳健性（新底图池/均匀噪声）", "稳健性"),
        ("SC/NC 与空间距离关系", "同一空间距离组内"),
        ("噪声方向几何示意（椭圆图）", "几何假设"),
        ("协方差强度插值扫描", "受控插值"),
        ("内部掩码 vs 像素噪声", "像素噪声与内部掩码下"),
        ("AUC 与 d′ 数值细节", "AUC 与等方差高斯"),
        ("等总方差下噪声结构探针", "等总方差下"),
        ("高斯上界为何超类别熵", "为什么高斯模型的上界"),
    ]
    jump_lines = []
    for label, key in jump_targets:
        match = [r["page"] for r in backup_records if r["title"].startswith(key)]
        assert len(match) == 1, "Jump target title mismatch: %s -> %s" % (label, match)
        jump_lines.append(f"{label} 第 {match[0]} 页")
    lines.append("  答疑跳转速查（按主题查页码）：")
    for i in range(0, len(jump_lines), 2):
        pair = jump_lines[i:i + 2]
        lines.append("    " + "   ｜   ".join(pair))

    tpl_path = ROOT / "report_src" / "改图与导出说明_template.txt"
    tpl = tpl_path.read_text(encoding="utf-8")
    ellipse_page = next(r["page"] for r in ctx.records if r["title"].startswith("几何假设"))
    replacements = {
        "{{total_slides}}": str(TOTAL_SLIDES),
        "{{main_slides}}": str(len(main_records)),
        "{{main_last_page}}": str(MAIN_SLIDE_COUNT),
        "{{main_first_backup_page}}": str(MAIN_SLIDE_COUNT + 1),
        "{{backup_slides}}": str(TOTAL_SLIDES - len(main_records)),
        "{{essential_main_slides}}": str(len(essential_records)),
        "{{flex_pages_str}}": "、".join(str(p) for p in flex_pages),
        "{{total_time_str}}": fmt_min(t_total),
        "{{compressed_time_str}}": fmt_min(t_comp),
        "{{talk_plan_lines}}": "\n".join(lines),
        "{{ellipse_page}}": str(ellipse_page),
        "{{native_charts}}": str(inv["native_charts"]),
        "{{native_tables}}": str(inv["native_tables"]),
    }
    out = tpl
    for k, v in replacements.items():
        out = out.replace(k, v)
    assert "{{" not in out, "Unreplaced token in instructions txt"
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
