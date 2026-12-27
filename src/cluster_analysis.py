# -*- coding: utf-8 -*-
"""聚类分析（对应笔记第 9 章）：无监督视角下类别结构是否可分。

做法：
  - 从普通样本中每类取 150 张（共 1500 张），分别用两种表示：
    (a) 手工特征 HOG+HSV（630 维）；
    (b) v3 ResNet18 倒数第二层 512 维嵌入（去掉分类头）。
  - 标准化 + PCA(50) 后，用 KMeans(10)、高斯混合 GMM(10)、层次聚类 Ward(10) 聚类；
  - 外部指标：ARI、NMI、聚类准确率（匈牙利匹配）；
    内部指标：Silhouette、Davies–Bouldin（只在 PCA 特征上算）。
  - 画 2×2 或 1×2 t-SNE 图（按真实类别着色）。

输出：results_v2/cluster_analysis.json、results_v2/cluster_tsne.png
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image
from sklearn.cluster import AgglomerativeClustering, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import (adjusted_rand_score, davies_bouldin_score,
                             normalized_mutual_info_score, silhouette_score)
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from course_baselines import color_features, hog_features, read_bgr  # noqa: E402

DATA = ROOT / "data"
OUT = ROOT / "results_v2"
SPLIT = ROOT / "splits" / "split_v2.json"
SEED = 42


def cluster_accuracy(y_true, y_pred):
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    classes = np.unique(y_true)
    clusters = np.unique(y_pred)
    cost = np.zeros((len(clusters), len(classes)))
    for i, c in enumerate(clusters):
        for j, t in enumerate(classes):
            cost[i, j] = -np.sum((y_pred == c) & (y_true == t))
    r, c = linear_sum_assignment(cost)
    mapping = {clusters[i]: classes[j] for i, j in zip(r, c)}
    mapped = np.array([mapping.get(p, -1) for p in y_pred])
    return float((mapped == y_true).mean())


def evaluate(name, X, y):
    scaler = StandardScaler()
    Z = scaler.fit_transform(X)
    pca = PCA(n_components=50, random_state=SEED)
    P = pca.fit_transform(Z)
    print(f"[{name}] PCA 解释方差 {pca.explained_variance_ratio_.sum():.3f}", flush=True)

    results = {}
    algos = {
        "k-means": KMeans(n_clusters=10, n_init=10, random_state=SEED),
        "GMM": GaussianMixture(n_components=10, covariance_type="diag", max_iter=100,
                               random_state=SEED),
        "层次聚类(Ward)": AgglomerativeClustering(n_clusters=10, linkage="ward"),
    }
    labels_pred = {}
    for algo_name, algo in algos.items():
        t0 = time.time()
        lab = algo.fit_predict(P) if algo_name != "GMM" else algo.fit(P).predict(P)
        labels_pred[algo_name] = lab
        results[algo_name] = {
            "ARI": round(float(adjusted_rand_score(y, lab)), 4),
            "NMI": round(float(normalized_mutual_info_score(y, lab)), 4),
            "ACC": round(cluster_accuracy(y, lab), 4),
            "silhouette": round(float(silhouette_score(P, lab)), 4),
            "davies_bouldin": round(float(davies_bouldin_score(P, lab)), 4),
            "seconds": round(time.time() - t0, 1),
        }
        print(f"  {algo_name:14s} ARI={results[algo_name]['ARI']} "
              f"NMI={results[algo_name]['NMI']} ACC={results[algo_name]['ACC']} "
              f"Sil={results[algo_name]['silhouette']}", flush=True)
    return results, P, labels_pred


def main():
    OUT.mkdir(exist_ok=True)
    sp = json.loads(SPLIT.read_text(encoding="utf-8"))
    classes = sp["classes"]
    per_class = 150
    rels, ys = [], []
    for ci, c in enumerate(classes):
        files = [r for r in sp["files"]["train"] + sp["files"]["val"] + sp["files"]["test"]
                 if r.startswith(c + "/") and not Path(r).name.startswith("hard_")]
        rng = np.random.RandomState(SEED + ci)
        rng.shuffle(files)
        take = files[:per_class]
        rels += take
        ys += [ci] * len(take)
    y = np.asarray(ys)
    print(f"聚类样本数 {len(rels)}，类别 {len(classes)}", flush=True)

    # (a) 手工特征
    t0 = time.time()
    Xh = []
    for r in rels:
        img = read_bgr(DATA / r)
        Xh.append(np.concatenate([hog_features(img), color_features(img)]))
    Xh = np.asarray(Xh, dtype=np.float32)
    print(f"HOG+HSV 提取 {time.time()-t0:.1f}s", flush=True)

    res_hog, P_hog, lab_hog = evaluate("HOG+HSV", Xh, y)

    # (b) CNN 嵌入
    import torch
    from torchvision import transforms
    from model import build_model
    ckpt = torch.load(ROOT / "checkpoints" / "best_model_v3.pth", map_location="cpu", weights_only=False)
    model = build_model(len(classes), use_pretrained=True)
    model.load_state_dict(ckpt["model_state"])
    model.fc = torch.nn.Identity()
    model.eval()
    tf = transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    t0 = time.time()
    embs = []
    with torch.no_grad():
        for i in range(0, len(rels), 32):
            chunk = rels[i:i + 32]
            x = torch.stack([tf(Image.open(DATA / r).convert("RGB")) for r in chunk])
            embs.append(model(x).numpy())
    Xc = np.concatenate(embs)
    print(f"CNN 嵌入提取 {time.time()-t0:.1f}s，形状 {Xc.shape}", flush=True)

    res_cnn, P_cnn, lab_cnn = evaluate("CNN 嵌入", Xc, y)

    # t-SNE 可视化（每类 150 张共 1500 点，降到 2 维）
    from sklearn.manifold import TSNE
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, P, title in [(axes[0], P_hog, "HOG+HSV (PCA50)"),
                         (axes[1], P_cnn, "ResNet18 embedding (PCA50)")]:
        ts = TSNE(n_components=2, perplexity=30, init="pca", random_state=SEED,
                  learning_rate="auto").fit_transform(P)
        for ci, c in enumerate(classes):
            ax.scatter(ts[y == ci, 0], ts[y == ci, 1], s=6, label=c, alpha=0.7)
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
        ax.legend(fontsize=7, markerscale=2, loc="best", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "cluster_tsne.png", dpi=150)
    plt.close(fig)

    out = {
        "n_samples": len(rels), "per_class": per_class, "classes": classes,
        "HOG+HSV": res_hog, "CNN_embedding": res_cnn,
        "note": "聚类为无监督任务，ARI/NMI/ACC 用真实标签做外部评价；silhouette/DBI 为内部指标",
    }
    (OUT / "cluster_analysis.json").write_text(
        json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", OUT / "cluster_analysis.json", OUT / "cluster_tsne.png")


if __name__ == "__main__":
    main()
