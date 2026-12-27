# -*- coding: utf-8 -*-
"""v2 数据划分：去重分簇 + 簇级分层划分（解决 P0-2 / P2-2）。

解决两个审查问题：
  1. 训练/验证/测试之间存在近重复（旧协议 806 张验证集中 103 张与训练集近重复）；
  2. 同一张图被标成两个类别（3 组 MD5 完全相同 + 2 组近重复）。

做法：
  - 对 data/ 内所有图片计算 8×8 dHash（粗筛）与 32×32 归一化灰度向量 + MD5（精验）；
  - 同类两两比较，dHash≤6 的候选对再用 MD5/相关系数确认（MD5 相同或 corr≥0.90）；
  - 用并查集把“同一张图/同源变体”合并成簇；跨类别冲突簇取多数类，其余副本隔离；
  - 整个簇只进同一个集合（hard_ 所在簇强制进训练集），按图片数做分层 70/15/15 划分。

产物：
  splits/split_v2.json    files{ train/val/test } + cluster 信息 + quarantine（不参与训练/评估）
  splits/dedup_report.txt 审计摘要
"""
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from config import BASE_DIR, DATA_DIR, RANDOM_SEED
from splits import EXTS, SPLIT_DIR, _fingerprint, _collect

SPLIT_PATH = SPLIT_DIR / "split_v2.json"


def dhash(path, size=8):
    with Image.open(path) as im:
        g = im.convert("L").resize((size + 1, size), Image.BILINEAR)
        px = list(g.getdata())
    bits, idx, w = 0, 0, size + 1
    for r in range(size):
        base = r * w
        for c in range(size):
            if px[base + c] > px[base + c + 1]:
                bits |= 1 << idx
            idx += 1
    return bits


def vec(path):
    with Image.open(path) as im:
        a = np.asarray(im.convert("L").resize((32, 32), Image.BILINEAR), dtype=np.float32)
    a = a.ravel()
    return (a - a.mean()) / (a.std() + 1e-6)


def md5(path):
    import hashlib
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


class DSU:
    def __init__(self, n):
        self.p = list(range(n))

    def find(self, x):
        while self.p[x] != x:
            self.p[x] = self.p[self.p[x]]
            x = self.p[x]
        return x

    def union(self, a, b):
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def main():
    SPLIT_DIR.mkdir(exist_ok=True)
    classes, items = _collect()
    rels = [r for r, _ in items]
    cls_of = dict(items)
    n = len(rels)
    print(f"数据 {n} 张，类别 {classes}", flush=True)

    paths = [DATA_DIR / r for r in rels]
    hashes = [dhash(p) for p in paths]
    vecs = np.stack([vec(p) for p in paths])
    md5s = [md5(p) for p in paths]
    print("签名计算完成", flush=True)

    dsu = DSU(n)
    by_cls = defaultdict(list)
    for i, r in enumerate(rels):
        by_cls[cls_of[r]].append(i)

    pairs_checked = pairs_verified = 0
    for cls, idxs in by_cls.items():
        for a in range(len(idxs)):
            i = idxs[a]
            hi = hashes[i]
            for b in range(a + 1, len(idxs)):
                j = idxs[b]
                d = (hi ^ hashes[j]).bit_count()
                if d > 6:
                    continue
                pairs_checked += 1
                same = md5s[i] == md5s[j]
                corr = float(vecs[i] @ vecs[j] / vecs[i].size)
                if same or corr >= 0.90:
                    pairs_verified += 1
                    dsu.union(i, j)

    # 跨类别：仅检查 MD5 完全相同的文件（dHash 碰撞太多）
    by_md5 = defaultdict(list)
    for i, m in enumerate(md5s):
        by_md5[m].append(i)
    cross_conflicts = 0
    for m, idxs in by_md5.items():
        if len({cls_of[rels[i]] for i in idxs}) > 1:
            cross_conflicts += 1
            for i in idxs[1:]:
                dsu.union(idxs[0], i)

    clusters = defaultdict(list)
    for i in range(n):
        clusters[dsu.find(i)].append(i)
    print(f"候选对 {pairs_checked}，确认同源 {pairs_verified}，"
          f"跨类冲突簇 {cross_conflicts}，簇数 {len(clusters)}", flush=True)

    # —— 跨类簇：保留多数类；众数并列时优先保留文件名不属 hard_ 的、再按名字序 ——
    for root, members in clusters.items():
        cs = {cls_of[rels[i]] for i in members}
        if len(cs) > 1:
            print("CONFLICT CLUSTER", len(members), cs, [rels[i] for i in members], flush=True)
    quarantine = []
    owner_cls = {}
    for root, members in clusters.items():
        cnt = Counter(cls_of[rels[i]] for i in members)
        if len(cnt) == 1:
            owner_cls[root] = next(iter(cnt))
        else:
            ordered = sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))
            best = ordered[0][0]
            contenders = [c for c, k in ordered if k == ordered[0][1]]
            if len(contenders) > 1:
                # 并列：用“非 hard_ 成员数”多者优先
                score = {c: sum(1 for i in members if cls_of[rels[i]] == c
                                and not Path(rels[i]).name.startswith("hard_"))
                         for c in contenders}
                best = sorted(contenders, key=lambda c: (-score[c], c))[0]
            owner_cls[root] = best
            for i in members:
                if cls_of[rels[i]] != best:
                    quarantine.append(rels[i])
    print(f"跨类冲突隔离 {len(quarantine)} 张：{[Path(q).name for q in quarantine]}", flush=True)

    # —— 簇级划分 ——
    rng = random.Random(RANDOM_SEED)
    cluster_members = {}
    for root, members in clusters.items():
        members = [i for i in members if rels[i] not in set(quarantine)]
        if members:
            cluster_members[root] = members

    by_class_clusters = defaultdict(list)
    for root, members in cluster_members.items():
        by_class_clusters[owner_cls[root]].append(root)

    train, val, test = [], [], []
    for cls in classes:
        roots = sorted(by_class_clusters[cls])
        rng.shuffle(roots)
        # hard_ 所在簇必须进训练集
        hard_roots = [r for r in roots
                      if any(Path(rels[i]).name.startswith("hard_") for i in cluster_members[r])]
        normal_roots = [r for r in roots if r not in set(hard_roots)]
        total_imgs = sum(len(cluster_members[r]) for r in normal_roots)
        n_val_target = int(round(total_imgs * 0.15))
        n_test_target = int(round(total_imgs * 0.15))
        val_roots, test_roots = [], []
        # 先按簇大小降序贪心填充，簇越少跨集合就无从谈起
        for r in sorted(normal_roots, key=lambda r: -len(cluster_members[r])):
            if sum(len(cluster_members[x]) for x in test_roots) < n_test_target:
                test_roots.append(r)
            elif sum(len(cluster_members[x]) for x in val_roots) < n_val_target:
                val_roots.append(r)
        tr_roots = [r for r in normal_roots if r not in set(test_roots) | set(val_roots)]
        for r in hard_roots + tr_roots:
            train += [rels[i] for i in cluster_members[r]]
        for r in val_roots:
            val += [rels[i] for i in cluster_members[r]]
        for r in test_roots:
            test += [rels[i] for i in cluster_members[r]]

    split = {
        "seed": RANDOM_SEED,
        "version": "v2-dedup-cluster",
        "fingerprint": _fingerprint(items),
        "n_total": n,
        "classes": classes,
        "files": {"train": sorted(train), "val": sorted(val), "test": sorted(test)},
        "quarantine": sorted(quarantine),
        "clusters": [sorted(rels[i] for i in m) for m in cluster_members.values()],
    }
    SPLIT_PATH.write_text(json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8")

    cnt = {k: Counter(Path(r).parent.name for r in split["files"][k]) for k in ("train", "val", "test")}
    lines = [f"数据 {n} 张；隔离 {len(quarantine)} 张；簇数 {len(cluster_members)}",
             f"train {len(train)} / val {len(val)} / test {len(test)}",
             f"{'类别':14s}{'train':>7s}{'val':>7s}{'test':>7s}"]
    for c in classes:
        lines.append(f"{c:14s}{cnt['train'][c]:7d}{cnt['val'][c]:7d}{cnt['test'][c]:7d}")
    report = "\n".join(lines)
    (SPLIT_DIR / "dedup_report.txt").write_text(report, encoding="utf-8")
    print("\n" + report)


if __name__ == "__main__":
    main()
