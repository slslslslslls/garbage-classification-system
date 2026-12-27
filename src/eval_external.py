# -*- coding: utf-8 -*-
"""外部真实图评估（诚实口径）：把“已见 / 未见”分开报告。

背景（为什么必须分开）：
    augment_hard_v15.py ~ augment_hard_v24.py 把 external_test/ 顶层的用户反馈图当作种子，
    生成 hard_ 变体写进 data/ 训练。于是这些“外部图”其实已经被训练过，把它们算进
    “未参与训练的外部准确率”会显著高估泛化能力（旧报告写“50 张未参与训练、50/50 全对”）。

本脚本：
    1. 从 external_test/external_labels.csv 读真值与 seen 标记（不再按文件名猜真值）；
    2. 分别统计 overall / seen / unseen 三组准确率，并给 Wilson 95% 置信区间；
    3. 输出每张图的 Top1、置信度、是否触发门控 TTA，便于在报告里逐条核对。

用法：
    python eval_external.py                       # 默认权重 + 门控 TTA(0.90)
    python eval_external.py --no-tta              # 关闭 TTA 对照
    python eval_external.py --ckpt checkpoints/best_model_10class_v23.pth --tag v23
"""
import argparse
import csv
import json
import math
from pathlib import Path

import torch
from PIL import Image

from config import BASE_DIR, IMAGENET_MEAN, IMAGENET_STD, IMG_SIZE
from predict import TTA_ANCHOR_THR, TTA_VIEWS, load_model

EXT_DIR = BASE_DIR / "external_test"
LABEL_CSV = EXT_DIR / "external_labels.csv"
OUT_DIR = BASE_DIR / "results_v2"
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def wilson_ci(k, n, z=1.96):
    """Wilson 置信区间（小样本、极端比例 k=n 时比 bootstrap 更合理）。"""
    if n == 0:
        return [0.0, 0.0]
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return [round(max(0.0, centre - half), 3), round(min(1.0, centre + half), 3)]


def load_labels():
    """读真值表；(file, label, seen) —— seen=True 表示该图被用作 hard_ 增强种子/存在训练集副本。"""
    if not LABEL_CSV.exists():
        raise SystemExit(f"缺少真值表 {LABEL_CSV}，请先生成（列：file,label,seen）")
    rows = list(csv.DictReader(open(LABEL_CSV, encoding="utf-8-sig")))
    return {r["file"]: (r["label"].strip(), r["seen"].strip().lower() in {"1", "true", "yes"})
            for r in rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="")
    ap.add_argument("--tag", default="v24")
    ap.add_argument("--no-tta", action="store_true")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    labels = load_labels()
    model, classes, device = load_model(BASE_DIR / args.ckpt if args.ckpt else None)

    import torchvision.transforms as T
    tf = T.Compose([
        T.Resize((IMG_SIZE, IMG_SIZE)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])

    def fwd(img):
        with torch.no_grad():
            return torch.softmax(model(tf(img).unsqueeze(0).to(device)), 1)[0]

    def crop(img, box):
        w, h = img.size
        l, u, r, d = box
        return img.crop((int(l * w), int(u * h), int(r * w), int(d * h)))

    files = sorted(p for p in EXT_DIR.iterdir() if p.is_file() and p.suffix.lower() in EXTS)
    rows = []
    for p in files:
        if p.name not in labels:
            print(f"[跳过] 真值表中没有 {p.name}")
            continue
        label, seen = labels[p.name]
        img = Image.open(p).convert("RGB")
        pf = fwd(img)
        full_top, full_conf = classes[int(pf.argmax())], float(pf.max())
        if args.no_tta or full_conf >= TTA_ANCHOR_THR:
            probs, triggered = pf, False
        else:
            probs = torch.stack([pf] + [fwd(crop(img, b)) for b in TTA_VIEWS[1:]]).mean(0)
            triggered = True
        top, conf = classes[int(probs.argmax())], float(probs.max())
        rows.append({"file": p.name, "label": label, "seen": seen,
                     "top1": top, "conf": round(conf, 4),
                     "full_top1": full_top, "full_conf": round(full_conf, 4),
                     "tta_triggered": triggered, "correct": top == label})
        print(f"{p.name:40s} {label:11s} -> {top:11s} {conf*100:5.1f}% "
              f"{'OK ' if top == label else 'ERR'} {'seen' if seen else 'unseen'}", flush=True)

    def summarize(subset, title):
        rs = [r for r in rows if subset is None or r["seen"] == subset]
        k, n = sum(r["correct"] for r in rs), len(rs)
        ci = wilson_ci(k, n)
        print(f"\n{title}: {k}/{n} = {k/max(n,1):.3f}  Wilson 95% CI {ci}")
        return {"n": n, "correct": k, "acc": k / max(n, 1), "wilson95": ci}

    print("\n===== 汇总 =====")
    out = {
        "ckpt": args.ckpt, "tta": not args.no_tta,
        "overall": summarize(None, "全体"),
        "seen": summarize(True, "已见（训练集中有同源增强/副本）"),
        "unseen": summarize(False, "未见（真正未参与训练）"),
        "rows": rows,
    }
    (OUT_DIR / f"external_eval_{args.tag}.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果已保存：{OUT_DIR / f'external_eval_{args.tag}.json'}")


if __name__ == "__main__":
    main()
