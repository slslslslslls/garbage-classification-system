# -*- coding: utf-8 -*-
"""
单张图片预测脚本（v20 起支持 CNN 视觉 + OCR 文字融合；v22 起加入自适应多裁剪 TTA；
v23 起默认全局多裁剪 TTA（全量 47 张 47/47）；v24 起默认改为“整图高置信锚定 + 低置信
多裁剪 TTA”（阈值 0.90，全量 50 张 50/50、0 回退）——v24 补外卖餐盒样本后，全局 6 视图
简单平均在 tea_dry_right.png 上出现“局部裁剪稀释整图强信号”的回退（整图 food 99.9%，
TTA 平均被局部绿色条索裁剪翻成 plastic 53.6%），而 medicine_01 这类“小目标+大背景”图整图
仅 51.9%、仍需局部裁剪放大修复，故用门控兼顾两者；显式传 tta_thr=None 可恢复 v23 全局平均，
传数值可恢复 v22 自适应门控）
用法：
    python predict.py 图片路径            # 视觉 Top3 + OCR 融合结论（默认 v24 门控 TTA）
    python predict.py 图片路径 --no-ocr   # 仅 CNN 视觉结果
    python predict.py 图片路径 --no-tta   # 关闭多裁剪 TTA，只用整图（用于对比）
示例：
    python predict.py data/plastic/1.jpg
"""
import sys
from pathlib import Path

import torch
from PIL import Image
from torchvision import transforms

from config import (MODEL_DIR, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE,
                    CLASS_NAMES_CN, CATEGORY_GUIDE)
from model import build_model


# 多裁剪 TTA 视图（相对坐标 l,u,r,d）：整图 + 中心 70% + 四角 62%（相邻块 38% 重叠）。
# 作用：缓解“目标在画面中占比很小、整图直接拉伸到 224×224 后细节丢失”的问题
#       （典型：透明袋装散装胶囊、远处密集瓶堆）。局部裁剪放大后，小目标更容易被看清。
TTA_VIEWS = [
    (0.00, 0.00, 1.00, 1.00),  # 整图
    (0.15, 0.15, 0.85, 0.85),  # 中心
    (0.00, 0.00, 0.62, 0.62),  # 左上
    (0.38, 0.00, 1.00, 0.62),  # 右上
    (0.00, 0.38, 0.62, 1.00),  # 左下
    (0.38, 0.38, 1.00, 1.00),  # 右下
]
# v22 自适应门控阈值（可选）：整图 Top1 置信度 >= 该值时直接采用整图结果、不做 TTA。
TTA_TRIGGER = 0.85
# v24 起默认门控阈值 TTA_ANCHOR_THR=0.90：整图 Top1 置信度 >=0.90 时锚定整图（主体占满画面、
# 整图极自信的图，不被 5 个局部裁剪的简单平均稀释——v24 补餐盒样本后 tea_dry_right 整图
# food 99.9% 却被全局 TTA 平均翻成 plastic 53.6%）；整图 <0.90 时才做 6 视图平均，保留对
# “小目标 + 大背景”图（如透明袋胶囊 v15new_medicine_01，整图仅 51.9%）的局部放大修复。
# 全量 50 张外部回归中 0.85/0.90/0.95 三档阈值均为 50/50，结论对阈值不敏感，取 0.90 居中。
# 历史：v23 曾默认 tta_thr=None（无条件全局平均），因 v23 补样后 medicine_01 整图置信度漂移到
# 97.5%、越过 0.85 门控而改全局；v24 该图整图回到 51.9%（低置信），门控可正常触发 TTA。
# 注意：门控依赖“错误图整图置信度不高”，若未来补样使 medicine_01 类客观歧义图整图再次高置信
# 错误，需重新评估（可改用冲突保护或针对性补样本）。显式传 tta_thr=None 恢复 v23 全局平均；
# 传 tta_thr=TTA_TRIGGER(0.85) 复现 v22 门控。
TTA_ANCHOR_THR = 0.90


def _resolve_ckpt(explicit=None):
    """显式指定权重时直接使用；否则按 v8 → v3 → 默认 best_model 顺序探测存在的权重。"""
    if explicit:
        p = Path(explicit)
        if not p.exists():
            raise SystemExit(f"[错误] 找不到模型文件：{p}\n请先运行训练脚本完成训练。")
        return p
    for name in ("best_model_v8.pth", "best_model_v3.pth", "best_model.pth"):
        p = MODEL_DIR / name
        if p.exists():
            return p
    raise SystemExit(
        f"[错误] 模型目录 {MODEL_DIR} 下未找到可用权重（best_model_v8/v3/best_model.pth）。\n"
        "请先运行训练脚本完成训练，或用 --ckpt 指定权重路径。"
    )


def load_model(ckpt_path=None, device=None):
    """加载训练好的最佳模型。"""
    ckpt_path = _resolve_ckpt(ckpt_path)

    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)

    model = build_model(
        num_classes=ckpt["num_classes"],
        use_pretrained=ckpt.get("use_pretrained", False),
    )
    missing, unexpected = model.load_state_dict(ckpt["model_state"], strict=False)
    if missing or unexpected:
        raise SystemExit(
            f"[错误] 权重与模型结构不匹配：missing={missing} unexpected={unexpected}\n"
            f"权重文件：{ckpt_path}"
        )
    model.to(device).eval()
    return model, ckpt["classes"], device


def _build_transform():
    return transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def _forward_probs(img, model, transform, device):
    """对单张 PIL 图做一次前向，返回 softmax 概率张量（类别顺序与模型 classes 一致）。"""
    x = transform(img).unsqueeze(0).to(device)
    with torch.no_grad():
        return torch.softmax(model(x), dim=1)[0]


def _crop_rel(img, box):
    """按相对坐标 (l,u,r,d) 裁剪 PIL 图，坐标取值 0~1。"""
    w, h = img.size
    l, u, r, d = box
    return img.crop((int(l * w), int(u * h), int(r * w), int(d * h)))


def _make_result(name_en: str, prob: float) -> dict:
    """把类别英文名 + 概率组装成网页/命令行统一的结果字典。"""
    category, advice = CATEGORY_GUIDE.get(name_en, ("未知类别", "请结合实际情况判断。"))
    return {
        "name_en": name_en,
        "name_cn": CLASS_NAMES_CN.get(name_en, name_en),
        "prob": float(prob),
        "category": category,
        "advice": advice,
    }


def predict_probs(image_path, model=None, classes=None, device=None, topk=3,
                  tta=True, tta_thr=TTA_ANCHOR_THR):
    """对单张图片做 CNN 前向，返回 (全类别概率字典, Top-k 结果列表)。

    tta=True（默认）时启用多裁剪 TTA：
      - tta_thr=TTA_ANCHOR_THR(0.90)（v24 起默认，整图锚定门控）：先对整图前向，整图 Top1
        置信度 >=0.90 时直接采用整图（主体占满、极自信的图不被局部裁剪平均稀释）；整图 <0.90
        时才对“整图 + 5 个局部裁剪”共 6 视图平均，放大局部小目标（如透明袋内胶囊、密集笔堆）。
        v24 全量 50 张外部回归 50/50、0 回退（0.85/0.90/0.95 三档阈值均 50/50）。
      - tta_thr=None（v23 全局 TTA）：始终对 6 个视图分别前向并对 softmax 概率取平均，
        用于复现/对比 v23 口径。
      - tta_thr=数值（v22 自适应门控）：先对整图前向，仅当整图 Top1 置信度 < tta_thr
        时才做 6 视图平均，高置信图直接返回整图（零额外开销、零扰动）。
    平均后的概率仍是合法分布（各视图 softmax 之和为 1）。
    """
    if model is None:
        model, classes, device = load_model(device=device)

    transform = _build_transform()
    img = Image.open(image_path).convert("RGB")

    p_full = _forward_probs(img, model, transform, device)

    # tta_thr=None：全局 TTA（v23 口径）；默认 0.90：整图高置信锚定、低置信才 TTA（v24）；
    # 显式数值：v22 自适应门控（整图低置信才 TTA）。
    do_tta = tta and (tta_thr is None or float(p_full.max()) < tta_thr)
    if do_tta:
        # 整图与各局部裁剪的概率平均，让小目标获得放大机会。
        view_probs = [p_full]
        for box in TTA_VIEWS[1:]:
            view_probs.append(_forward_probs(_crop_rel(img, box), model, transform, device))
        probs_t = torch.stack(view_probs, dim=0).mean(dim=0)
    else:
        probs_t = p_full

    probs = {classes[i]: float(probs_t[i]) for i in range(len(classes))}

    topk = min(topk, len(classes))
    values, indices = probs_t.topk(topk)
    results = [
        _make_result(classes[idx], value)
        for value, idx in zip(values.tolist(), indices.tolist())
    ]
    return probs, results


def predict_image(image_path, model=None, classes=None, device=None, topk=3, tta=True):
    """对单张图片做预测，返回 Top-k 结果（含中文名、置信度、投放建议）。"""
    _, results = predict_probs(
        image_path, model=model, classes=classes, device=device, topk=topk, tta=tta
    )
    return results


def predict_with_ocr(image_path, model=None, classes=None, device=None, topk=3, tta=True):
    """CNN 视觉 + OCR 文字融合预测（v20 新增；v22 起视觉侧默认带自适应 TTA；v24 起默认门控锚定）。

    返回字典：
      visual_top3 : 纯视觉 Top-k
      fused_top3  : 视觉概率与 OCR 证据温和融合后的 Top-k（仅展示用）
      final       : 融合规则最终采用的类别结果（含投放建议）
      ocr         : ocr_helper.analyze 的完整结果（文字、命中词、决策说明）
      probs       : CNN 全类别概率
    """
    from ocr_helper import analyze

    probs, visual_top3 = predict_probs(
        image_path, model=model, classes=classes, device=device, topk=topk, tta=tta
    )
    ocr = analyze(image_path, probs)

    fused = ocr["fused_probs"]
    fused_top = sorted(fused.items(), key=lambda kv: kv[1], reverse=True)[:topk]
    fused_top3 = [_make_result(en, p) for en, p in fused_top]

    final_en = ocr["final_class"]
    final = _make_result(final_en, fused[final_en])

    return {
        "visual_top3": visual_top3,
        "fused_top3": fused_top3,
        "final": final,
        "ocr": ocr,
        "probs": probs,
    }


def main():
    if len(sys.argv) < 2:
        print("用法：python predict.py <图片路径> [--no-ocr] [--no-tta] [--ckpt 权重路径]")
        print("示例：python predict.py data/plastic/1.jpg")
        print("      python predict.py external_test/battery.jpg --ckpt checkpoints/best_model_v3.pth")
        return

    image_path = sys.argv[1]
    use_ocr = "--no-ocr" not in sys.argv
    use_tta = "--no-tta" not in sys.argv
    ckpt = None
    if "--ckpt" in sys.argv:
        ci = sys.argv.index("--ckpt")
        if ci + 1 < len(sys.argv):
            ckpt = sys.argv[ci + 1]

    if ckpt:
        model, classes, device = load_model(ckpt)
    else:
        model = classes = device = None

    if not use_ocr:
        results = predict_image(image_path, model=model, classes=classes, device=device,
                                tta=use_tta)
        print(f"\n图片：{image_path}")
        print("-" * 60)
        for rank, r in enumerate(results, start=1):
            print(
                f"Top{rank}：{r['name_cn']}（{r['name_en']}）"
                f"  置信度 {r['prob'] * 100:.2f}%  →  {r['category']}"
            )
        print("-" * 60)
        print(f"投放建议：{results[0]['advice']}")
        return

    out = predict_with_ocr(image_path, model=model, classes=classes, device=device, tta=use_tta)
    ocr = out["ocr"]
    final = out["final"]

    print(f"\n图片：{image_path}")
    print("=" * 64)
    print("【CNN 视觉模型 Top3】")
    for rank, r in enumerate(out["visual_top3"], start=1):
        print(f"  Top{rank}：{r['name_cn']}（{r['name_en']}） {r['prob']*100:.2f}%")

    print("\n【OCR 文字识别】")
    if ocr["ocr_text"].strip():
        for text, score in ocr["ocr_lines"]:
            print(f"  · {text}  ({score*100:.1f}%)")
    else:
        print("  （未识别到文字）")

    print("\n【融合判定】")
    print("  " + ocr["reason"])
    print("-" * 64)
    print(f"最终结果：{final['name_cn']}（{final['name_en']}）"
          f"  融合置信度 {final['prob']*100:.2f}%  →  {final['category']}")
    print(f"投放建议：{final['advice']}")


if __name__ == "__main__":
    main()
