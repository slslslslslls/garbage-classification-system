# -*- coding: utf-8 -*-
"""可复现、可审计的数据划分（v2 协议）。

为什么要单独一个模块：
    旧版 train.py 用 `random.Random(42).shuffle(全部索引)` 现场划分，划分结果依赖
    “当前目录下恰好有哪些文件”。一旦新增/删除任何一张普通样本，整个验证集组成都会漂移，
    于是“v16 新增样本重划验证集导致旧书回退”这类现象其实是协议副作用，而不是模型现象。
    本模块把划分固化成 JSON 文件：同一份数据永远得到同一组 train/val/test，
    数据变化时显式报错并要求人工确认重建。

划分规则：
    1. 文件名以 hard_ 开头的困难增强样本 -> 强制全部进 train（同源变体不进验证/测试）；
    2. 其余普通样本 -> 按类别分层 70% / 15% / 15% 划为 train / val / test；
    3. 类别内先按文件名排序再固定种子打乱，保证跨机器、跨 Python 版本一致。

用法：
    from splits import load_split
    sp = load_split()          # 数据与 JSON 不一致时抛错
    sp = load_split(rebuild=True)   # 数据确实更新了，重建并覆盖 JSON
"""
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from config import DATA_DIR, RANDOM_SEED, BASE_DIR

EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
SPLIT_DIR = BASE_DIR / "splits"
SPLIT_PATH = SPLIT_DIR / "split_v1.json"
TRAIN_RATIO, VAL_RATIO, TEST_RATIO = 0.70, 0.15, 0.15


def _collect():
    """扫描 data/，返回 [(相对路径, 类别), ...]（相对路径使用 / 分隔，便于跨平台）。"""
    items = []
    classes = sorted(p.name for p in DATA_DIR.iterdir() if p.is_dir())
    for cls in classes:
        for f in sorted((DATA_DIR / cls).iterdir()):
            if f.is_file() and f.suffix.lower() in EXTS:
                items.append((f"{cls}/{f.name}", cls))
    return classes, items


def _fingerprint(items):
    h = hashlib.sha256()
    for rel, _ in sorted(items):
        h.update(rel.encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()


def build_split(seed=RANDOM_SEED):
    """按分层比例生成划分，返回 dict。"""
    classes, items = _collect()
    rng = random.Random(seed)

    hard = [(r, c) for r, c in items if Path(r).name.startswith("hard_")]
    normal = defaultdict(list)
    for r, c in items:
        if not Path(r).name.startswith("hard_"):
            normal[c].append(r)

    train, val, test = [r for r, _ in hard], [], []
    for c in classes:
        files = sorted(normal[c])
        rng.shuffle(files)
        n = len(files)
        n_test = int(round(n * TEST_RATIO))
        n_val = int(round(n * VAL_RATIO))
        # 小类至少保留 1 张测试、1 张验证（若样本足够）
        if n >= 6:
            n_val = max(1, n_val)
            n_test = max(1, n_test)
        test += files[:n_test]
        val += files[n_test:n_test + n_val]
        train += files[n_test + n_val:]

    split = {
        "seed": seed,
        "ratio": {"train": TRAIN_RATIO, "val": VAL_RATIO, "test": TEST_RATIO},
        "fingerprint": _fingerprint(items),
        "n_total": len(items),
        "classes": classes,
        "files": {"train": sorted(train), "val": sorted(val), "test": sorted(test)},
    }
    return split


def verify_split(split):
    """校验 JSON 与当前数据一致；返回 (ok, message)。"""
    classes, items = _collect()
    all_files = {r for r, _ in items}
    listed = set(split["files"]["train"]) | set(split["files"]["val"]) | set(split["files"]["test"])
    missing = all_files - listed
    extra = listed - all_files
    if split["fingerprint"] != _fingerprint(items):
        return False, (f"数据指纹已变化（JSON={split['fingerprint'][:8]}，"
                       f"当前={_fingerprint(items)[:8]}）：新增 {len(missing)} 张、"
                       f"消失 {len(extra)} 张。确认后请用 rebuild=True 重建划分。")
    return True, "ok"


def load_split(rebuild=False, seed=RANDOM_SEED):
    """读取（或重建）固定划分。"""
    SPLIT_DIR.mkdir(exist_ok=True)
    if SPLIT_PATH.exists() and not rebuild:
        split = json.loads(SPLIT_PATH.read_text(encoding="utf-8"))
        ok, msg = verify_split(split)
        if not ok:
            raise RuntimeError(msg)
        return split

    split = build_split(seed)
    SPLIT_PATH.write_text(json.dumps(split, ensure_ascii=False, indent=1), encoding="utf-8")
    return split


def summary(split):
    """打印划分概况（各类 train/val/test 数量）。"""
    cnt = {k: Counter(Path(r).parent.name for r in split["files"][k])
           for k in ("train", "val", "test")}
    lines = [f"划分文件：{SPLIT_PATH}",
             f"总数 {split['n_total']} 张：train {len(split['files']['train'])} / "
             f"val {len(split['files']['val'])} / test {len(split['files']['test'])}",
             f"{'类别':14s}{'train':>7s}{'val':>7s}{'test':>7s}"]
    for c in split["classes"]:
        lines.append(f"{c:14s}{cnt['train'][c]:7d}{cnt['val'][c]:7d}{cnt['test'][c]:7d}")
    return "\n".join(lines)


if __name__ == "__main__":
    print(summary(load_split(rebuild="--rebuild" in __import__("sys").argv)))
