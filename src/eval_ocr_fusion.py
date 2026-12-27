# -*- coding: utf-8 -*-
"""
OCR 融合全量回归（v20 新增，可复现实验脚本）
================================================================
对 external_test/ 顶层全部回归图，对比“纯 CNN 视觉 Top1”与“视觉 + OCR 融合 Top1”，
输出每张图的视觉结果、OCR 建议、融合决策模式与对错，并汇总修复/回退清单。

用法（在项目根目录）：
    & 'E:\\pycharm下载\\python.exe' eval_ocr_fusion.py
    & 'E:\\pycharm下载\\python.exe' eval_ocr_fusion.py checkpoints/best_model_10class_v20.pth v20+OCR

输出：
    控制台打印 + 项目根 ocr_fusion_regression_<标签>.txt
"""
import os
import sys
import glob
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

from predict import load_model, predict_probs  # noqa: E402
import ocr_helper  # noqa: E402

# 支持 `--no-tta` 开关（其余位置参数为 权重路径、标签）；--no-tta 时只用整图、不做多裁剪 TTA
NO_TTA = "--no-tta" in sys.argv
_pos = [a for a in sys.argv[1:] if not a.startswith("--")]
CKPT = _pos[0] if len(_pos) > 0 else r"checkpoints\best_model.pth"
TAG = _pos[1] if len(_pos) > 1 else "current"
OUT = ROOT / f"ocr_fusion_regression_{TAG}.txt"

model, classes, device = load_model(CKPT)
print(f"loaded {CKPT}")


def expected_of(n: str) -> str:
    """文件名 -> 人工标注真值（与历史回归口径一致）。"""
    n = n.lower()
    if n.startswith("v15new_medicine") or "medicine" in n:
        return "medicine"
    if n.startswith("v15new_clothes") or "bag_" in n or "shoes" in n:
        return "clothes"
    # v24：被剩饭/油污污染的一次性外卖餐盒、泡沫餐盒、餐具（容器被污染、不可回收）-> trash；
    #       必须置于下方 plastic 的 "takeout" 规则之前，否则 takeout_dirty_* 会先命中 plastic。
    if "takeout_dirty" in n or "dirty_mealbox" in n or "dirty_foam" in n:
        return "trash"
    if (n.startswith("v15new_plastic") or n.startswith("v16new_plastic")
            or n.startswith("v18new_plastic") or "plastic" in n or "foil" in n
            or "bottle_pile" in n or "bottles_color" in n or "takeout" in n):
        return "plastic"
    if "battery" in n:
        return "battery"
    # v23：废弃笔/文具（混合材质 + 残留墨水，国内主流口径归其他垃圾）-> trash
    if "pens_pile" in n or "stationery" in n or "pen_" in n:
        return "trash"
    # v23：废弃书本/教材/书箱 -> paper（其中纸箱部分属 cardboard，二者大类同为可回收物）
    if "book_old" in n or "books_box" in n or "book_" in n:
        return "paper"
    if "can_crushed" in n:
        return "metal"
    if "tea_" in n:
        return "food_waste"
    return "UNKNOWN"


files = sorted(
    p for p in glob.glob(str(ROOT / "external_test" / "*"))
    if os.path.isfile(p) and p.lower().endswith((".jpg", ".jpeg", ".png", ".webp", ".bmp"))
)

lines = []


def out(s=""):
    print(s)
    lines.append(s)


out(f"\n===== OCR 融合回归 [{TAG}]  共 {len(files)} 张  "
    f"口径: {'整图无TTA' if NO_TTA else '整图锚定门控TTA(0.90)+OCR'} =====")
out(f"{'file':42s} {'真值':11s} | {'视觉Top1':18s} {'对?':2s} | {'OCR建议':16s} | {'融合final':16s} {'对?':2s} | 模式")
out("-" * 130)

vis_ok = fus_ok = 0
fixed, regressed, changed = [], [], []
mode_count = {}

for p in files:
    name = os.path.basename(p)
    exp = expected_of(name)
    probs, top3 = predict_probs(p, model=model, classes=classes, device=device,
                                topk=3, tta=not NO_TTA)
    v = top3[0]
    ocr = ocr_helper.analyze(p, probs)
    f_en = ocr["final_class"]
    v_ok = v["name_en"] == exp
    f_ok = f_en == exp
    vis_ok += v_ok
    fus_ok += f_ok
    mode_count[ocr["mode"]] = mode_count.get(ocr["mode"], 0) + 1

    if not v_ok and f_ok:
        fixed.append(name)
    if v_ok and not f_ok:
        regressed.append(name)
    if v["name_en"] != f_en:
        changed.append((name, v["name_en"], f_en, ocr["mode"]))

    ocr_best = ocr["ocr_best"] or "-"
    trig = "/".join(ocr["trigger_words"][:3]) if ocr["trigger_words"] else ""
    ocr_cell = f"{ocr_best}({ocr['ocr_score']:.0f}) {trig}"[:16]
    mark_v = "✓" if v_ok else "✗"
    mark_f = "✓" if f_ok else "✗"
    out(f"{name[:40]:42s} {exp:11s} | {v['name_en']:12s}{v['prob']*100:5.1f}% {mark_v:2s} | "
        f"{ocr_cell:16s} | {f_en:12s} {mark_f:2s} | {ocr['mode']}")

out("-" * 130)
out(f"纯视觉 Top1 正确：{vis_ok}/{len(files)}")
out(f"视觉+OCR 融合正确：{fus_ok}/{len(files)}")
out(f"模式分布：{mode_count}")
out(f"\n融合修复（视觉错→融合对）{len(fixed)} 张：")
for n in fixed:
    out("  + " + n)
out(f"融合回退（视觉对→融合错）{len(regressed)} 张：")
for n in regressed:
    out("  ! " + n)
out(f"\n最终类别被 OCR 改变的图 {len(changed)} 张：")
for n, a, b, m in changed:
    out(f"  · {n}: {a} -> {b}  [{m}]")

out("\n" + "=" * 100)
out("重点图 OCR 文本与决策：")
FOCUS = ["takeout_box_user.png", "medicine_blister_white_user.png", "medicine_boxes_user.png",
         "can_crushed.jpg", "battery.jpg", "battery_row.png", "foil_pouch_user.jpg",
         "bottle_pile_user.jpg", "v15new_medicine_02.jpg", "v15new_medicine_05.jpg",
         "book_old_user.png", "books_box_user.png", "pens_pile_user.png",
         "stationery_set_user.png", "tea_wet_user.png", "bag_vintage_wrong.png",
         "takeout_dirty_green_user.png", "takeout_dirty_foam_user.png",
         "takeout_clear_user.png"]
for name in FOCUS:
    p = ROOT / "external_test" / name
    if not p.exists():
        continue
    probs, top3 = predict_probs(str(p), model=model, classes=classes, device=device,
                                topk=3, tta=not NO_TTA)
    ocr = ocr_helper.analyze(str(p), probs)
    out(f"\n### {name}")
    out("  视觉Top3: " + " | ".join(f"{r['name_en']} {r['prob']*100:.1f}%" for r in top3))
    txt = ocr["ocr_text"].replace("\n", " / ")[:160] or "(无文字)"
    out(f"  OCR文本: {txt}")
    out(f"  决策[{ocr['mode']}]: {ocr['reason']}")

OUT.write_text("\n".join(lines), encoding="utf-8")
print("\n已保存:", OUT)
print("DONE")
