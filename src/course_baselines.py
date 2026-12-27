# -*- coding: utf-8 -*-
"""课程模型对照：把笔记里第 3~8 章的模型放到同一份手工特征上比较。

覆盖：逻辑回归、LDA（线性判别）、高斯朴素贝叶斯、决策树（CART）、kNN、线性 SVM、
RBF-SVM、随机森林、AdaBoost。所有模型使用相同的 HOG+HSV 630 维特征、同一训练集
（split_v2 的普通样本，不含 hard_ 增强）与同一测试集（605 张）。
同时输出：
  - 5 折分层交叉验证（准确率 / 宏 F1 / 宏 AUC）
  - 测试集指标（准确率 / 宏 F1 / 宏 AUC）与拟合耗时
  - 决策树深度曲线（预剪枝效果，用于 4.x 节讨论过拟合）
  - 测试集预测（供 McNemar 检验复用）

用法：python course_baselines.py
"""
import json
import sys
import time
import warnings
from pathlib import Path

import cv2
import numpy as np
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import AdaBoostClassifier, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC, SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from config import RANDOM_SEED  # noqa: E402

warnings.filterwarnings("ignore")

DATA = ROOT / "data"
OUT = ROOT / "results_v2"
SPLIT = ROOT / "splits" / "split_v2.json"
CACHE = OUT / "features_hog_hsv_v2.npz"


def read_bgr(path):
    buf = np.fromfile(str(path), dtype=np.uint8)
    if buf.size == 0:
        return None
    return cv2.imdecode(buf, cv2.IMREAD_COLOR)


def hog_features(bgr):
    img = cv2.resize(bgr, (128, 128), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    ang = np.mod(np.arctan2(gy, gx), np.pi)
    bin_idx = np.minimum((ang / np.pi * 9).astype(np.int32), 8)
    cell = 16
    ys, xs = np.mgrid[0:128, 0:128]
    cy, cx = ys // cell, xs // cell
    hist = np.zeros((9, 8, 8), dtype=np.float32)
    for k in range(9):
        m = bin_idx == k
        np.add.at(hist[k], (cy[m], cx[m]), mag[m])
    blocks = hist.reshape(9, 4, 2, 4, 2).transpose(1, 3, 2, 4, 0).reshape(4, 4, 36)
    norm = np.linalg.norm(blocks, axis=2, keepdims=True) + 1e-6
    return (blocks / norm).ravel()


def color_features(bgr):
    small = cv2.resize(bgr, (96, 96), interpolation=cv2.INTER_AREA)
    hsv = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)
    feats = []
    for ch in range(3):
        hist = cv2.calcHist([hsv], [ch], None, [16], [0, 180 if ch == 0 else 256])
        feats.append(cv2.normalize(hist, hist).ravel())
    feats.append(hsv.reshape(-1, 3).mean(0) / 255.0)
    feats.append(hsv.reshape(-1, 3).std(0) / 255.0)
    return np.concatenate(feats).astype(np.float32)


def extract(paths):
    X = []
    for p in paths:
        img = read_bgr(p)
        if img is None:
            raise RuntimeError(f"读取失败 {p}")
        X.append(np.concatenate([hog_features(img), color_features(img)]))
    return np.asarray(X, dtype=np.float32)


def macro_auc(y, scores):
    try:
        n = len(np.unique(y))
        if n == 2:
            return roc_auc_score(y, scores[:, 1] if scores.ndim == 2 else scores)
        return roc_auc_score(y, scores, multi_class="ovr", average="macro")
    except Exception as e:
        return None


def scores_of(clf, X):
    if hasattr(clf, "predict_proba"):
        return clf.predict_proba(X)
    if hasattr(clf, "decision_function"):
        return clf.decision_function(X)
    return None


def main():
    OUT.mkdir(exist_ok=True)
    sp = json.loads(SPLIT.read_text(encoding="utf-8"))
    classes = sp["classes"]

    def normal(part):
        return [r for r in sp["files"][part] if not Path(r).name.startswith("hard_")]

    tr_rel, te_rel = normal("train"), normal("test")
    va_rel = normal("val")
    print(f"普通样本：train {len(tr_rel)} / val {len(va_rel)} / test {len(te_rel)}", flush=True)

    if CACHE.exists():
        z = np.load(CACHE, allow_pickle=True)
        Xtr, ytr = z["Xtr"], z["ytr"]
        Xte, yte = z["Xte"], z["yte"]
        Xva, yva = z["Xva"], z["yva"]
        print("已加载特征缓存", Xtr.shape, flush=True)
    else:
        t0 = time.time()
        def y_of(rels):
            return np.array([classes.index(Path(r).parent.name) for r in rels])
        Xtr, ytr = extract([DATA / r for r in tr_rel]), y_of(tr_rel)
        Xva, yva = extract([DATA / r for r in va_rel]), y_of(va_rel)
        Xte, yte = extract([DATA / r for r in te_rel]), y_of(te_rel)
        np.savez_compressed(CACHE, Xtr=Xtr, ytr=ytr, Xva=Xva, yva=yva, Xte=Xte, yte=yte,
                            tr_rel=np.array(tr_rel), va_rel=np.array(va_rel), te_rel=np.array(te_rel))
        print(f"特征提取完成 {Xtr.shape[1]} 维，{time.time()-t0:.1f}s", flush=True)

    def scaled(est):
        return make_pipeline(StandardScaler(), est)

    models = {
        "逻辑回归": lambda: scaled(LogisticRegression_()),
        "LDA（收缩）": lambda: LinearDiscriminantAnalysis(solver="lsqr", shrinkage="auto"),
        "高斯朴素贝叶斯": lambda: GaussianNB(),
        "决策树（CART）": lambda: DecisionTreeClassifier(random_state=RANDOM_SEED),
        "kNN（k=5）": lambda: scaled(KNeighborsClassifier(n_neighbors=5, n_jobs=1)),
        "线性 SVM": lambda: scaled(LinearSVC(dual=False, max_iter=5000)),
        "RBF-SVM": lambda: scaled(SVC(kernel="rbf", C=1.0, gamma="scale")),
        "随机森林": lambda: RandomForestClassifier(n_estimators=150, n_jobs=1, random_state=RANDOM_SEED),
        "AdaBoost": lambda: AdaBoostClassifier(n_estimators=100, random_state=RANDOM_SEED),
    }

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_SEED)
    results, test_preds = {}, {}
    for name, factory in models.items():
        t0 = time.time()
        clf = factory()
        clf.fit(Xtr, ytr)
        fit_s = round(time.time() - t0, 1)
        pred = clf.predict(Xte)
        sc = scores_of(clf, Xte)
        test_acc = float(accuracy_score(yte, pred))
        test_f1 = float(f1_score(yte, pred, average="macro"))
        test_auc = macro_auc(yte, sc) if sc is not None else None
        if sc is None or test_auc is None:
            print(f"  [提示] {name} 无法计算 AUC，跳过", flush=True)
        test_preds[name] = pred

        cv_acc, cv_f1, cv_auc = [], [], []
        for k, (a, b) in enumerate(skf.split(Xtr, ytr), 1):
            c = factory()
            c.fit(Xtr[a], ytr[a])
            p = c.predict(Xtr[b])
            s = scores_of(c, Xtr[b])
            cv_acc.append(float(accuracy_score(ytr[b], p)))
            cv_f1.append(float(f1_score(ytr[b], p, average="macro")))
            if s is not None:
                cv_auc.append(macro_auc(ytr[b], s))
        results[name] = {
            "cv_acc_mean": round(float(np.mean(cv_acc)), 4), "cv_acc_std": round(float(np.std(cv_acc)), 4),
            "cv_macro_f1_mean": round(float(np.mean(cv_f1)), 4),
            "cv_macro_auc_mean": round(float(np.mean([v for v in cv_auc if v is not None])), 4)
            if any(v is not None for v in cv_auc) else None,
            "cv_acc_list": [round(v, 4) for v in cv_acc],
            "cv_macro_f1_list": [round(v, 4) for v in cv_f1],
            "test_acc": round(test_acc, 4), "test_macro_f1": round(test_f1, 4),
            "test_macro_auc": round(test_auc, 4) if test_auc is not None else None,
            "fit_seconds": fit_s,
        }
        print(f"{name:14s} test acc={test_acc:.4f} f1={test_f1:.4f} auc={test_auc} "
              f"| cv acc={np.mean(cv_acc):.4f}±{np.std(cv_acc):.4f} | {fit_s}s", flush=True)

    np.savez_compressed(OUT / "classic_test_predictions_v2.npz",
                        **{k: v for k, v in test_preds.items()},
                        yte=yte, classes=np.array(classes))

    # 决策树深度曲线（预剪枝）
    depth_rows = []
    for d in range(1, 16):
        dt = DecisionTreeClassifier(max_depth=d, random_state=RANDOM_SEED)
        dt.fit(Xtr, ytr)
        depth_rows.append({
            "depth": d,
            "train_acc": round(float(accuracy_score(ytr, dt.predict(Xtr))), 4),
            "val_acc": round(float(accuracy_score(yva, dt.predict(Xva))), 4),
            "val_macro_f1": round(float(f1_score(yva, dt.predict(Xva), average="macro")), 4),
        })
        print(f"DT depth {d:2d}: train {depth_rows[-1]['train_acc']:.4f} "
              f"val {depth_rows[-1]['val_acc']:.4f}", flush=True)

    # 画深度曲线
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot([r["depth"] for r in depth_rows], [r["train_acc"] for r in depth_rows], "o-", label="Train")
    ax.plot([r["depth"] for r in depth_rows], [r["val_acc"] for r in depth_rows], "s-", label="Val")
    ax.set_xlabel("max_depth"); ax.set_ylabel("Accuracy")
    ax.set_title("Decision Tree: depth vs accuracy (pre-pruning)")
    ax.legend(); ax.grid(alpha=.3); fig.tight_layout()
    fig.savefig(OUT / "dt_depth_curve.png", dpi=150); plt.close(fig)

    out = {
        "feature": "HOG(576)+HSV(54)=630", "split": "split_v2.json 普通样本（不含 hard_）",
        "n_train": len(tr_rel), "n_val": len(va_rel), "n_test": len(te_rel),
        "results": results, "decision_tree_depth_curve": depth_rows,
    }
    (OUT / "course_baselines.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", OUT / "course_baselines.json")


def LogisticRegression_():
    from sklearn.linear_model import LogisticRegression
    return LogisticRegression(max_iter=2000, C=1.0)


if __name__ == "__main__":
    main()
