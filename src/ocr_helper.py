# -*- coding: utf-8 -*-
"""
OCR 文字识别辅助分类模块（v20 新增）
================================================================
设计动机：
    药品盒/药板、易拉罐、外卖餐盒、纸箱等包装物上通常印有明确的产品类型文字
    （如“国药准字/胶囊/OTC”“易拉罐/可乐”“餐盒/可微波/PP”“纸箱/快递”）。
    当视觉模型被电商营销图、黑底反光、密集堆叠等干扰而误判时，OCR 文字可作为
    独立证据与视觉结果互相印证。

融合原则（稳健、可解释、不喧宾夺主）：
    1. CNN 视觉模型始终是主分类器，OCR 只做“佐证 / 纠偏”；
    2. 图中没有文字、或文字未命中任何类别关键词时，完全以视觉为准；
    3. 仅当 OCR 命中“强标识词”（权重 >= 4，如 餐盒/国药准字/易拉罐/纸箱），
       且视觉 Top1 置信度不足（< VISION_CONFIDENT）、两者不一致时，才用文字纠偏；
    4. 视觉高置信（>= VISION_CONFIDENT）但与文字冲突时，维持视觉并提示人工复核，
       避免包装上的无关材质文字（如药盒上的“塑料”）误导；
    5. 弱关键词（权重 <= 3）只作展示参考，不单独翻转结果。

依赖：rapidocr-onnxruntime（ONNX 模型随包自带，CPU 可跑，无需联网下载模型）。
"""
import re
import threading

# ---------------------------------------------------------------------------
# 1) OCR 引擎懒加载（首次调用时初始化，避免拖慢网页启动）
# ---------------------------------------------------------------------------
_ENGINE = None
_LOCK = threading.Lock()  # Gradio 多请求下串行化 OCR 推理，保证引擎线程安全


def get_engine():
    global _ENGINE
    if _ENGINE is None:
        from rapidocr_onnxruntime import RapidOCR
        _ENGINE = RapidOCR()
    return _ENGINE


def extract_text(image_path):
    """对图片做 OCR。

    返回 (full_text, lines, error)：
      full_text : 拼接后的全部文字（换行分隔）
      lines     : [(文本, 置信度 float), ...]
      error     : 异常信息（正常为 None）；OCR 失败不影响主分类流程
    """
    try:
        engine = get_engine()
        with _LOCK:
            result, _elapse = engine(str(image_path))
    except Exception as exc:  # 引擎缺失/图片损坏等都不应让网页崩溃
        return "", [], f"OCR 引擎异常：{exc}"

    if not result:
        return "", [], None

    lines = []
    for item in result:
        try:
            text = str(item[1]).strip()
            score = float(item[2])
        except (IndexError, TypeError, ValueError):
            continue
        if text:
            lines.append((text, score))

    full_text = "\n".join(t for t, _ in lines)
    return full_text, lines, None


# ---------------------------------------------------------------------------
# 2) 关键词词典：类别 -> [(关键词, 权重)]
#    权重 5 = 几乎唯一的强标识（国药准字/易拉罐/餐盒/纸箱）
#          4 = 强标识（胶囊/可乐/可微波/快递/电池/玻璃）
#          3 = 中等证据（塑料/一次性/啤酒/食品级）
#          2 = 弱证据（药/瓶/包/AA，仅作参考，不单独纠偏）
#    匹配时：含中文的词按“去空白子串”匹配；纯英文/数字按“词边界”匹配，
#    避免 pp 误命中 apple、aa 误命中单词内部等问题。
# ---------------------------------------------------------------------------
OCR_KEYWORDS = {
    "medicine": [
        ("国药准字", 5), ("OTC", 5), ("处方药", 5), ("适应症", 4),
        ("胶囊", 4), ("药片", 4), ("药板", 4), ("药膏", 4), ("软膏", 4),
        ("滴眼液", 4), ("眼药", 4), ("阿莫西林", 5), ("头孢", 5),
        ("布洛芬", 4), ("感冒", 3), ("退烧", 3), ("消炎", 3),
        ("维生素", 3), ("喷雾", 3), ("铝塑", 3), ("有效期", 3),
        ("口服", 2), ("外用", 2), ("服用", 2), ("药", 2),
        ("pharmacy", 4), ("medicine", 4), ("tablet", 4),
        ("capsule", 4), ("pill", 3), ("drug", 3),
    ],
    "metal": [
        ("易拉罐", 5), ("铝罐", 5), ("马口铁", 4), ("罐头", 4),
        ("可乐", 4), ("雪碧", 4), ("饮料罐", 4), ("铝箔餐盒", 5),
        ("啤酒", 3), ("锡纸", 3), ("铝制", 3), ("金属", 2),
        ("metal", 4), ("aluminum", 4), ("tin can", 4),
    ],
    "plastic": [
        ("餐盒", 5), ("打包盒", 5), ("饭盒", 5), ("保鲜盒", 4),
        ("外卖", 4), ("分格", 4), ("可微波", 5), ("可冷藏", 4),
        ("塑料袋", 4), ("塑料瓶", 4), ("矿泉水", 4), ("PP", 4),
        ("PET", 4), ("塑料", 3), ("一次性", 3), ("食品级", 3),
        ("饮料瓶", 3), ("PVC", 3), ("打包", 3), ("吸管", 2),
        ("瓶盖", 2), ("套/箱", 2),
        ("plastic", 4), ("polypropylene", 4), ("microwave", 3),
        ("food container", 3),
    ],
    "cardboard": [
        ("纸箱", 5), ("快递盒", 5), ("瓦楞", 5), ("纸板", 4),
        ("包装箱", 4), ("快递", 4), ("物流", 3), ("邮政", 3),
        ("cardboard", 4), ("carton", 4), ("corrugated", 4),
    ],
    "paper": [
        ("报纸", 5), ("打印纸", 5), ("复印纸", 5), ("书本", 4),
        ("图书", 4), ("传单", 4), ("纸张", 4), ("杂志", 3),
        ("笔记本", 3), ("paper", 4), ("newspaper", 4), ("book", 3),
    ],
    "glass": [
        ("玻璃瓶", 5), ("玻璃杯", 5), ("玻璃", 4), ("glass", 4),
    ],
    "battery": [
        ("电池", 5), ("充电电池", 5), ("锂电池", 5), ("纽扣电池", 5),
        ("蓄电池", 5), ("毫安", 4), ("mAh", 4), ("镍氢", 4),
        ("镍镉", 4), ("正极", 3), ("负极", 3),
        ("battery", 5), ("AA", 2), ("AAA", 2),
    ],
    "clothes": [
        ("衣服", 4), ("服装", 4), ("裤子", 4), ("鞋子", 4),
        ("纺织", 4), ("纯棉", 4), ("背包", 3), ("涤纶", 3),
        ("尺码", 2), ("裤", 3), ("裙", 3), ("袜", 2),
        ("clothes", 4), ("shoes", 4), ("apparel", 4),
    ],
    "food_waste": [
        ("茶叶", 5), ("茶渣", 5), ("厨余", 5), ("果皮", 4),
        ("蛋壳", 4), ("剩菜", 4), ("菜叶", 4), ("咖啡渣", 4),
        ("果核", 3), ("food", 3), ("tea", 3),
    ],
    "trash": [
        ("尿不湿", 5), ("纸尿裤", 5), ("烟蒂", 5), ("纸巾", 4),
        ("湿巾", 4), ("口罩", 4), ("卫生纸", 3), ("陶瓷", 3),
        ("diaper", 5), ("mask", 3), ("trash", 4),
    ],
}

# 融合阈值（集中管理，便于用全量回归调优）
VISION_CONFIDENT = 0.80   # 视觉 Top1 置信度 >= 此值视为“自信”，OCR 不强行翻转
STRONG_WEIGHT = 4         # 命中权重 >= 4 的词视为强标识
STRONG_SCORE = 4.0        # OCR 建议类累计得分 >= 此值视为强证据


def _compact(text: str) -> str:
    """去空白并小写，用于中文子串匹配。"""
    return re.sub(r"\s+", "", text.lower())


def _kw_in(kw: str, text_compact: str, text_space: str) -> bool:
    """判断关键词是否出现在 OCR 文本中（中文子串 / 英文词边界）。"""
    kw_l = kw.lower()
    if re.search(r"[\u4e00-\u9fff]", kw):
        return kw_l.replace(" ", "") in text_compact
    pattern = r"(?<![a-z0-9])" + re.escape(kw_l) + r"(?![a-z0-9])"
    return re.search(pattern, text_space) is not None


def score_text(full_text: str) -> dict:
    """对 OCR 全文做关键词匹配，返回每个类别的得分与命中词。"""
    text_compact = _compact(full_text)
    text_space = full_text.lower()
    scores = {}
    for cls, kws in OCR_KEYWORDS.items():
        total = 0.0
        hits = []
        for kw, weight in kws:
            if _kw_in(kw, text_compact, text_space):
                total += weight
                hits.append({"keyword": kw, "weight": weight})
        scores[cls] = {"score": total, "hits": hits}
    return scores


def _strong_hits(hits):
    return [h for h in hits if h["weight"] >= STRONG_WEIGHT]


def fuse(probs: dict, full_text: str, lines: list) -> dict:
    """把 CNN 全类别概率与 OCR 文字证据融合，给出最终类别与可解释说明。

    参数
    ----
    probs : {类别英文名: 概率}，10 类全概率（和为 1）
    full_text, lines : extract_text 的返回

    返回
    ----
    dict，含 final_class / visual_top / ocr_best / mode / reason /
         trigger_words / scores / fused_probs 等，供网页与回归脚本使用。
    """
    visual_top = max(probs, key=probs.get)
    visual_prob = probs[visual_top]

    scores = score_text(full_text)
    ranked = sorted(scores.items(), key=lambda kv: kv[1]["score"], reverse=True)
    ocr_best, best_info = ranked[0]
    ocr_score = best_info["score"]
    strong_hits = _strong_hits(best_info["hits"])
    has_strong = bool(strong_hits) and ocr_score >= STRONG_SCORE

    # 温和融合概率（仅用于展示“若按比例融合”的分布，不直接决定最终类）
    total_score = sum(v["score"] for v in scores.values())
    if total_score > 0:
        ocr_prob = {c: scores[c]["score"] / total_score for c in probs}
        fused_probs = {
            c: 0.65 * probs[c] + 0.35 * ocr_prob[c] for c in probs
        }
    else:
        fused_probs = dict(probs)

    trigger_words = [h["keyword"] for h in strong_hits]

    # —— 决策规则 ——
    if not full_text.strip():
        final_class = visual_top
        mode = "no_text"
        reason = "未识别到可用于分类的文字，以视觉模型结果为准。"
    elif total_score == 0:
        final_class = visual_top
        mode = "no_keyword"
        reason = "识别到了文字，但未命中明确的类别关键词，以视觉模型结果为准。"
    elif has_strong and ocr_best == visual_top:
        final_class = visual_top
        mode = "agree"
        reason = (f"视觉模型与文字证据一致：识别到强标识词 {trigger_words}，"
                  f"均指向「{ocr_best}」，判定可信。")
    elif has_strong and ocr_best != visual_top and visual_prob < VISION_CONFIDENT:
        final_class = ocr_best
        mode = "ocr_override"
        reason = (f"视觉模型初步判为「{visual_top}」（置信度 {visual_prob*100:.1f}%，不够自信），"
                  f"但 OCR 识别到 {trigger_words} 等「{ocr_best}」强标识文字，"
                  f"按文字证据纠偏为「{ocr_best}」。")
    elif has_strong and ocr_best != visual_top and visual_prob >= VISION_CONFIDENT:
        final_class = visual_top
        mode = "vision_keep"
        reason = (f"视觉模型高置信判为「{visual_top}」（{visual_prob*100:.1f}%）；"
                  f"文字虽指向「{ocr_best}」（{trigger_words}），但视觉置信度高，"
                  f"暂以视觉为准，建议人工复核是否为包装上的无关文字。")
    else:
        # 仅有弱证据：不翻转，维持视觉，文字仅作参考
        final_class = visual_top
        mode = "weak_only"
        weak_words = [h["keyword"] for h in best_info["hits"]]
        reason = (f"识别到弱文字线索 {weak_words}（不足以单独定类），"
                  f"以视觉模型结果「{visual_top}」为准。")

    return {
        "final_class": final_class,
        "visual_top": visual_top,
        "visual_prob": visual_prob,
        "ocr_best": ocr_best if total_score > 0 else None,
        "ocr_score": ocr_score,
        "ocr_hits": best_info["hits"],
        "trigger_words": trigger_words,
        "strong": has_strong,
        "mode": mode,
        "reason": reason,
        "scores": scores,
        "fused_probs": fused_probs,
        "ocr_text": full_text,
        "ocr_lines": lines,
    }


def analyze(image_path, probs: dict) -> dict:
    """一站式：OCR + 融合。probs 为 CNN 全类别概率字典。"""
    full_text, lines, error = extract_text(image_path)
    result = fuse(probs, full_text, lines)
    result["ocr_error"] = error
    return result
