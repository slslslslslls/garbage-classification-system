# -*- coding: utf-8 -*-
"""聚类分析的严格口径：只用 v3 测试集的 605 张（训练时未见）计算聚类指标。"""
import json
import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from course_baselines import color_features, hog_features, read_bgr  # noqa: E402
from cluster_analysis import evaluate  # noqa: E402

DATA = ROOT / "data"
OUT = ROOT / "results_v2"


def main():
    sp = json.loads((ROOT / "splits" / "split_v2.json").read_text(encoding="utf-8"))
    classes = sp["classes"]
    rels = sp["files"]["test"]
    y = np.array([classes.index(r.split("/")[0]) for r in rels])
    print("test-only samples", len(rels), flush=True)

    Xh_list = []
    for r in rels:
        img = read_bgr(DATA / r)
        Xh_list.append(np.concatenate([hog_features(img), color_features(img)]))
    Xh = np.asarray(Xh_list, dtype=np.float32)
    res_hog, P_hog, _ = evaluate("HOG+HSV(test-only)", Xh, y)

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
    embs = []
    with torch.no_grad():
        for i in range(0, len(rels), 32):
            chunk = rels[i:i + 32]
            x = torch.stack([tf(Image.open(DATA / r).convert("RGB")) for r in chunk])
            embs.append(model(x).numpy())
    res_cnn, P_cnn, _ = evaluate("CNN(test-only)", np.concatenate(embs), y)

    # t-SNE 图（test-only）
    from sklearn.manifold import TSNE
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    for ax, P, title in [(axes[0], P_hog, "HOG+HSV (PCA50)"),
                         (axes[1], P_cnn, "ResNet18 embedding (PCA50)")]:
        ts = TSNE(n_components=2, perplexity=30, init="pca", random_state=42,
                  learning_rate="auto").fit_transform(P)
        for ci, c in enumerate(classes):
            ax.scatter(ts[y == ci, 0], ts[y == ci, 1], s=8, label=c, alpha=0.75)
        ax.set_title(title); ax.set_xticks([]); ax.set_yticks([])
        ax.legend(fontsize=7, markerscale=2, loc="best", ncol=2)
    fig.tight_layout()
    fig.savefig(OUT / "cluster_tsne_test.png", dpi=150)
    plt.close(fig)

    out = {"n_samples": len(rels), "HOG+HSV": res_hog, "CNN_embedding": res_cnn,
           "note": "仅用 v3 测试集（未参与训练）做聚类；聚类无绝对最优，指标仅用于两种表示的比较"}
    (OUT / "cluster_test_only.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    print("saved", OUT / "cluster_test_only.json")


if __name__ == "__main__":
    main()
