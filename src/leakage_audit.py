# -*- coding: utf-8 -*-
"""泄漏审计：用感知哈希（dHash）检查数据集中是否存在“同一张图出现在不同集合”的情况。

背景：
    旧协议只用文件名前缀 hard_ 来隔离困难增强变体，这只覆盖了“程序生成的增强变体”，
    覆盖不到两类更隐蔽的泄漏：
      ① 网络搜图时同一张图片被重复下载到训练集与验证/测试集（甚至标成不同类别）；
      ② external_test 里的图被当作增强种子写进 data/（augment_hard_v*.py 明确引用了
         external_test 中的文件），于是“未参与训练的外部图”实际已被训练过。
    本脚本把两类问题都量化成 CSV，可放进项目 CI：有跨集合近重复就返回非 0 退出码。

用法：
    python leakage_audit.py                 # 审计 data/ 内部 + external_test
    python leakage_audit.py --threshold 6   # 收紧/放宽 dHash 距离阈值

输出：
    audit/leakage_pairs.csv        所有可疑配对（含距离、两个文件、两个集合）
    audit/leakage_summary.json     汇总（每个集合的泄漏图片数量）
"""
import argparse
import csv
import hashlib
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from PIL import Image

from config import DATA_DIR, BASE_DIR

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
AUDIT_DIR = BASE_DIR / "audit"
EXT_DIR = BASE_DIR / "external_test"
SPLIT_PATH = BASE_DIR / "splits" / "split_v1.json"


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


def hamming(a, b):
    return (a ^ b).bit_count()


def md5_of(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def gray_vec(path):
    """32×32 灰度、零均值单位方差向量；相关系数 >=0.90 视为“同一张图的变体”。"""
    with Image.open(path) as im:
        g = im.convert("L").resize((32, 32), Image.BILINEAR)
    a = np.asarray(g, dtype=np.float32).ravel()
    return (a - a.mean()) / (a.std() + 1e-6)


def verify(pa, pb):
    """二次验证：MD5 完全一致，或 32×32 归一化相关系数 >=0.90。

    dHash 在纯白背景商品图上会碰撞（不同电池/垃圾图 dHash 相同），只用 dHash 会高估泄漏；
    因此脚本先粗筛（dHash）再精验（MD5 / 相关系数），报告里只承诺“精验通过”的数量。
    """
    if md5_of(pa) == md5_of(pb):
        return True, 1.0
    va, vb = gray_vec(pa), gray_vec(pb)
    corr = float(np.dot(va, vb) / va.size)
    return corr >= 0.90, corr


def split_of(rel):
    """读取 splits 文件，返回该相对路径属于哪个集合。"""
    if not SPLIT_PATH.exists():
        return "unknown"
    sp = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
    for part in ("train", "val", "test"):
        if rel in set(sp["files"][part]):
            return part
    return "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threshold", type=int, default=6, help="dHash 汉明距离阈值")
    args = ap.parse_args()
    AUDIT_DIR.mkdir(exist_ok=True)

    items = []
    for cls_dir in sorted(p for p in DATA_DIR.iterdir() if p.is_dir()):
        for f in sorted(cls_dir.iterdir()):
            if f.suffix.lower() in EXTS:
                try:
                    items.append({"path": f, "rel": f"{cls_dir.name}/{f.name}",
                                  "cls": cls_dir.name, "set": split_of(f"{cls_dir.name}/{f.name}"),
                                  "hash": dhash(f)})
                except Exception as exc:
                    print(f"[跳过] {f.name}: {exc}")
    ext = []
    if EXT_DIR.exists():
        for f in sorted(EXT_DIR.iterdir()):
            if f.is_file() and f.suffix.lower() in EXTS:
                try:
                    ext.append({"path": f, "rel": f"external_test/{f.name}",
                                "cls": "external", "set": "external", "hash": dhash(f)})
                except Exception as exc:
                    print(f"[跳过] {f.name}: {exc}")
    print(f"data {len(items)} 张，external_test 顶层 {len(ext)} 张", flush=True)

    # ① data/ 内部：同类别内两两粗筛（dHash），再精验（MD5 / 相关系数）
    by_cls = defaultdict(list)
    for it in items:
        by_cls[it["cls"]].append(it)
    cand, verified = [], []
    for cls, group in by_cls.items():
        for i in range(len(group)):
            a = group[i]
            for j in range(i + 1, len(group)):
                b = group[j]
                if a["set"] == b["set"] or a["set"] == "unknown" or b["set"] == "unknown":
                    continue
                d = hamming(a["hash"], b["hash"])
                if d > args.threshold:
                    continue
                ok, corr = verify(a["path"], b["path"])
                row = {"a": a["rel"], "a_set": a["set"], "b": b["rel"], "b_set": b["set"],
                       "dhash": d, "corr": round(corr, 3), "verified": ok}
                cand.append(row)
                if ok:
                    verified.append(row)

    # 跨类别完全重复（dHash=0 且经 MD5/相关系数确认）——多半是同一张图被标成两类
    cross_class = []
    for i, a in enumerate(items):
        for b in items[i + 1:]:
            if a["cls"] == b["cls"] or hamming(a["hash"], b["hash"]) != 0:
                continue
            ok, corr = verify(a["path"], b["path"])
            if ok:
                cross_class.append({"a": a["rel"], "b": b["rel"], "corr": round(corr, 3)})

    # ② external_test 顶层 vs data/：同样先粗筛再精验
    ext_hits = []
    for e in ext:
        best = None
        for it in items:
            d = hamming(e["hash"], it["hash"])
            if best is None or d < best[0]:
                best = (d, it)
        if best and best[0] <= args.threshold + 2:
            d, it = best
            ok, corr = verify(e["path"], it["path"])
            ext_hits.append({"external": e["rel"], "dist": d, "corr": round(corr, 3),
                             "verified": ok, "data": it["rel"],
                             "same_class": it["cls"] == _expected(e["rel"])})

    with open(AUDIT_DIR / "leakage_pairs.csv", "w", newline="", encoding="utf-8-sig") as fh:
        w = csv.DictWriter(fh, fieldnames=["kind", "a", "a_set", "b", "b_set",
                                           "dhash", "corr", "verified"])
        w.writeheader()
        for r in cand:
            w.writerow({"kind": "cross_split", **r})
        for r in cross_class:
            w.writerow({"kind": "cross_class_dup", "a": r["a"], "a_set": split_of(r["a"]),
                        "b": r["b"], "b_set": split_of(r["b"]), "dhash": 0,
                        "corr": r["corr"], "verified": True})

    affected = {"val": set(), "test": set()}
    for r in verified:
        for side in ("a", "b"):
            s = r[f"{side}_set"]
            if s in affected:
                affected[s].add(r[side])

    summary = {
        "dhash_threshold": args.threshold,
        "n_data": len(items),
        "n_external": len(ext),
        "cross_split_candidates": len(cand),
        "cross_split_verified": len(verified),
        "val_images_affected": len(affected["val"]),
        "test_images_affected": len(affected["test"]),
        "val_total": 605,
        "test_total": 605,
        "cross_class_dup_verified": len(cross_class),
        "cross_class_pairs": cross_class,
        "external_near_dup_verified": sum(1 for h in ext_hits if h["verified"]),
        "external_near_dup_list": [h["external"] for h in ext_hits if h["verified"]],
    }
    (AUDIT_DIR / "leakage_summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")

    print("\n===== 泄漏审计汇总 =====")
    print(f"data 内部跨集合候选（dHash≤{args.threshold}）：{len(cand)} 对，"
          f"精验通过（MD5 相同或 corr≥0.90）：{len(verified)} 对")
    print(f"受影响的 val 图：{len(affected['val'])} 张；test 图：{len(affected['test'])} 张")
    print(f"跨类别重复（同图异标）：{len(cross_class)} 对")
    print(f"external_test 顶层与 data/ 精验近重复："
          f"{summary['external_near_dup_verified']} / {len(ext)} 张")
    print(f"明细：{AUDIT_DIR / 'leakage_pairs.csv'}")
    if verified or cross_class or summary["external_near_dup_verified"]:
        print("\n[结论] 存在泄漏/标注噪声，报告中“未参与训练”“干净验证集”等表述需按本审计修正。")
        raise SystemExit(1)


def _expected(rel):
    """按文件名推断 external 图的真值类别（仅用于判断重复是否同类，不参与评分）。"""
    n = Path(rel).name.lower()
    rules = [
        (("takeout_dirty", "dirty_mealbox", "dirty_foam"), "trash"),
        (("v15new_medicine", "medicine"), "medicine"),
        (("v15new_clothes", "bag_", "shoes"), "clothes"),
        (("v15new_plastic", "v16new_plastic", "v18new_plastic", "plastic", "foil",
          "bottle", "takeout"), "plastic"),
        (("battery",), "battery"),
        (("pens_pile", "stationery", "pen_"), "trash"),
        (("book_old", "books_box", "book_"), "paper"),
        (("can_crushed",), "metal"),
        (("tea_",), "food_waste"),
    ]
    for keys, cls in rules:
        if any(k in n for k in keys):
            return cls
    return "unknown"


if __name__ == "__main__":
    main()
