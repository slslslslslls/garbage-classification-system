# -*- coding: utf-8 -*-
"""传统机器学习基线（课程第 3 / 4 章口径：手工特征 + 经典分类器）。

为什么需要它：
    本报告课程为《机器学习》，而旧版只有“CNN 基线 vs ResNet18”，缺少传统机器学习对照，
    无法说明“深度特征相对手工特征到底强多少”，也无法体现交叉验证、模型选择等课程要点。

做法：
    1. 手工特征：HOG（方向梯度直方图，刻画形状/边缘）+ HSV 颜色直方图（刻画材质与颜色）；
    2. 分类器：线性 SVM（LinearSVC）、随机森林（对应第 4 章决策树集成）、kNN；
    3. 评估：① 5 折分层交叉验证（只使用普通样本，排除 hard_ 同源增强，避免虚高）
             ② 在 splits.py 固定划分的 test 集上评估，和 CNN / ResNet18 可比。

用法：
    python baseline_classic.py            # 全量特征 + 5 折 CV + test 评估
    python baseline_classic.py --quick    # 只跑 2 折、子采样，用于快速自检
"""
import argparse
import json
import time
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

from config import DATA_DIR, BASE_DIR, RANDOM_SEED
from splits import load_split

OUT_DIR = BASE_DIR / "results_v2"


def hog_features(bgr):
    """HOG 特征（128×128 灰度图：16×16 cell、2×2 cell 组成 block、9 个无符号方向）。

    维度 = 8×8 block × 2×2 cell × 9 bin = 576。cell 取 16 像素是速度与表达力的折中：
    4500 张图在 CPU 上约 30 秒可提完特征，便于在课程报告里现场复现。

    说明：本机 OpenCV 构建未提供 cv2.HOGDescriptor，这里用 NumPy 手写等价实现。
    """
    img = cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)          # 无符号梯度 0~π
    bin_idx = np.minimum((ang / np.pi * 9).astype(np.int32), 8)

    cell = 16
    ys, xs = np.mgrid[0:128, 0:128]
    cy, cx = ys // cell, xs // cell                  # 8×8 个 cell
    hist = np.zeros((9, 8, 8), dtype=np.float32)
    for k in range(9):
        m = bin_idx == k
        np.add.at(hist[k], (cy[m], cx[m]), mag[m])

    blocks = hist.reshape(9, 4, 2, 4, 2).transpose(1, 3, 2, 4, 0).reshape(4, 4, 36)
    norm = np.linalg.norm(blocks, axis=2, keepdims=True) + 1e-6
    return (blocks / norm).ravel()


def color_features(bgr):
    """HSV 三通道各 16 bin 直方图 + 均值/标准差，共 54 维，刻画颜色与材质。"""
    small = cv2.resize(bgr, (96, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    feats = []
    for ch in range(3):
        hist = cv2.calcHist([hsv], [ch], None, [16], [0, 180 if ch == 0 else 256])
        feats.append(cv2.normalize(hist, hist).ravel())
    feats.append(hsv.reshape(-1, 3).mean(0) / 255.0)
    feats.append(hsv.reshape(-1, 3).std(0) / 255.0)
    return np.concatenate(feats).astype(np.float32)


def read_bgr(path):
    """读取图片：Windows 下路径含中文时 cv2.imread 会失败，改用 np.fromfile + imdecode。"""
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def extract(paths):
    X, y, bad = [], [], []
    for rel, label in paths:
        p = DATA_DIR / rel
        img = read_bgr(p)
        if img is None:
            bad.append(rel)
            continue
        X.append(np.concatenate([hog_features(img), color_features(img)]))
        y.append(label)
    if bad:
        print(f"[警告] 读取失败 {len(bad)} 张，已跳过：{bad[:3]}")
    return np.asarray(X, dtype=np.float32), np.asarray(y)


def rel_of(split, part, classes):
    idx = {c: i for i, c in enumerate(classes)}
    return [(r, idx[Path(r).parent.name]) for r in split["files"][part]]


def evaluate_holdout(models, Xtr, ytr, Xte, yte, names):
    rows = []
    for name, factory in models.items():
        t0 = time.time()
        clf = factory()
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        rows.append({
            "model": name,
            "test_acc": float(accuracy_score(yte, pred)),
            "test_macro_f1": float(f1_score(yte, pred, average="macro")),
            "fit_seconds": round(time.time() - t0, 1),
        })
        print(f"{name:18s} test_acc={rows[-1]['test_acc']:.4f} "
              f"macroF1={rows[-1]['test_macro_f1']:.4f} ({rows[-1]['fit_seconds']}s)", flush=True)
    return rows


def cross_validate(models, X, y, quick=False):
    folds = 2 if quick else 5
    skf = StratifiedKFold(n_splits=folds, shuffle=True, random_state=RANDOM_SEED)
    results = {}
    for name, factory in models.items():
        accs, f1s = [], []
        for k, (tr, te) in enumerate(skf.split(X, y), 1):
            t_fit = time.time()
            clf = factory()
            clf.fit(X[tr], y[tr])
            pred = clf.predict(X[te])
            accs.append(accuracy_score(y[te], pred))
            f1s.append(f1_score(y[te], pred, average="macro"))
            print(f"  [{name}] fold {k}/{folds}: acc={accs[-1]:.4f} f1={f1s[-1]:.4f} ({time.time()-t_fit:.1f}s)", flush=True)
        results[name] = {
            "cv_acc_mean": float(np.mean(accs)), "cv_acc_std": float(np.std(accs)),
            "cv_macro_f1_mean": float(np.mean(f1s)), "cv_macro_f1_std": float(np.std(f1s)),
        }
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--split-file", default="split_v1.json")
    args = ap.parse_args()

    OUT_DIR.mkdir(exist_ok=True)
    split = json.loads((BASE_DIR / "splits" / args.split_file).read_text(encoding="utf-8"))
    classes = split["classes"]

    # 只使用普通样本（排除 hard_ 同源增强）做传统模型评估，保证与 CNN 的对比口径干净
    def normal(part):
        return [(r, c) for r, c in rel_of(split, part, classes)
                if not Path(r).name.startswith("hard_")]

    tr, va, te = normal("train"), normal("val"), normal("test")
    if args.quick:
        # 分层子采样：直接切片会切出单一类别，导致分类器报“只有一个类”
        def take(rows, per_class):
            out = []
            for c in range(len(classes)):
                out += [r for r in rows if r[1] == c][:per_class]
            return out
        tr, va, te = take(tr, 20), take(va, 5), take(te, 5)
    print(f"普通样本数：train {len(tr)} / val {len(va)} / test {len(te)}", flush=True)

    t0 = time.time()
    Xtr, ytr = extract(tr)
    Xva, yva = extract(va)
    Xte, yte = extract(te)
    print(f"特征维度 {Xtr.shape[1]}，提取耗时 {time.time()-t0:.1f}s", flush=True)

    models = {
        # 线性模型：多分类逻辑回归（课程第 3 章）
        "HOG+Color+LogReg": lambda: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=1000, C=1.0)),
        # 决策树集成：随机森林（课程第 4 章）
        "HOG+Color+RF": lambda: RandomForestClassifier(
            n_estimators=150, n_jobs=1, random_state=RANDOM_SEED),
        # 惰性学习基线：kNN
        "HOG+Color+kNN": lambda: make_pipeline(
            StandardScaler(), KNeighborsClassifier(n_neighbors=5, n_jobs=1)),
    }

    print("\n== 分层交叉验证（普通样本）==", flush=True)
    cv = cross_validate(models, np.vstack([Xtr, Xva, Xte]),
                        np.concatenate([ytr, yva, yte]), quick=args.quick)
    print("\nCV 结果：", json.dumps(cv, ensure_ascii=False), flush=True)

    print("\n== 固定 test 集（与 CNN 同一划分）==", flush=True)
    hold = evaluate_holdout(models, Xtr, ytr, Xte, yte, classes)

    out = {
        "feature_dim": int(Xtr.shape[1]),
        "n_train": len(tr), "n_val": len(va), "n_test": len(te),
        "cv": cv, "holdout": hold,
        "split_file": args.split_file,
        "note": "传统基线仅使用普通样本，不含 hard_ 增强；test 划分取自 split-file",
    }
    out_path = OUT_DIR / ("baseline_classic_" + Path(args.split_file).stem + ".json")
    out_path.write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n结果已保存：{out_path}")


if __name__ == "__main__":
    main()
