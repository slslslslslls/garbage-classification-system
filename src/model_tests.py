# -*- coding: utf-8 -*-
"""模型比较检验：v3 与课程模型、以及课程模型之间的 McNemar 检验。

笔记第 2 章指出：测试性能不能直接比较，需要统计检验。这里在同一个 605 张测试集上：
  - 重新计算 v3 的预测与概率（与 course_baselines 的测试集一致）；
  - 读取 course_baselines 保存的经典模型预测；
  - 对 McNemar 检验（连续性校正）给出 b、c、统计量与 p 值；
  - 输出 v3 的宏平均 OvR AUC。

用法：python model_tests.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torchvision import transforms

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from model import build_model  # noqa: E402

DATA = ROOT / "data"
OUT = ROOT / "results_v2"
SPLIT = ROOT / "splits" / "split_v2.json"


def mcnemar(y, p1, p2):
    y, p1, p2 = np.asarray(y), np.asarray(p1), np.asarray(p2)
    c1, c2 = (p1 == y), (p2 == y)
    b = int(np.sum(c1 & ~c2))
    c = int(np.sum(~c1 & c2))
    if b + c == 0:
        return {"b": 0, "c": 0, "stat": 0.0, "p_value": 1.0}
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    from scipy.stats import chi2
    p = float(chi2.sf(stat, df=1))
    return {"b": b, "c": c, "stat": round(float(stat), 4), "p_value": round(p, 6)}


def main():
    sp = json.loads(SPLIT.read_text(encoding="utf-8"))
    classes = sp["classes"]
    test_rels = sp["files"]["test"]

    # v3 推理
    ckpt = torch.load(ROOT / "checkpoints" / "best_model_v3.pth", map_location="cpu", weights_only=False)
    model = build_model(len(classes), use_pretrained=True)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    tf = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    probs = []
    with torch.no_grad():
        for i in range(0, len(test_rels), 32):
            chunk = test_rels[i:i + 32]
            x = torch.stack([tf(Image.open(DATA / r).convert("RGB")) for r in chunk])
            probs.append(torch.softmax(model(x), 1).numpy())
    probs = np.concatenate(probs)
    pred_v3 = probs.argmax(1)
    y = np.array([classes.index(r.split("/")[0]) for r in test_rels])

    out = {"v3": {
        "accuracy": round(float(accuracy_score(y, pred_v3)), 4),
        "macro_f1": round(float(f1_score(y, pred_v3, average="macro")), 4),
        "macro_auc_ovr": round(float(roc_auc_score(y, probs, multi_class="ovr", average="macro")), 4),
    }}
    print("v3:", out["v3"], flush=True)

    z = np.load(OUT / "classic_test_predictions_v2.npz", allow_pickle=True)
    y2 = z["yte"]
    assert len(y2) == len(y) and (y2 == y).all(), "测试集顺序不一致"

    # v3 vs 经典模型
    tests_vs_v3 = {}
    for name in z.files:
        if name in ("yte", "classes"):
            continue
        p = z[name]
        tests_vs_v3[name] = mcnemar(y, pred_v3, p)
    out["v3_vs_classic"] = tests_vs_v3

    # 经典模型之间（选代表性的 3 组）
    pairs = [("随机森林", "逻辑回归"), ("随机森林", "决策树（CART）"),
             ("随机森林", "RBF-SVM")]
    classic_vs_classic = {}
    for a, b in pairs:
        if a in z.files and b in z.files:
            classic_vs_classic[f"{a} vs {b}"] = mcnemar(y, z[a], z[b])
    out["classic_vs_classic"] = classic_vs_classic

    # 保存预测
    np.savez_compressed(OUT / "v3_test_predictions.npz", pred=pred_v3, probs=probs, y=y)

    (OUT / "model_tests.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(out, ensure_ascii=False, indent=1))
    print("saved", OUT / "model_tests.json")


if __name__ == "__main__":
    main()
