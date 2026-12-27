# -*- coding: utf-8 -*-
"""
垃圾分类识别 —— Gradio 网页演示系统（v20 起 CNN 视觉 + OCR 文字融合，v22 起加入多裁剪 TTA，v24 起默认整图锚定门控 TTA 0.90）
运行方式：
    python app.py
启动后用浏览器打开终端里显示的本地地址（默认 http://127.0.0.1:7860），
上传图片即可看到识别结果、所属大类、投放建议，以及 OCR 文字识别的辅助证据。
"""
import os

import gradio as gr

from predict import load_model, predict_with_ocr, _resolve_ckpt
from config import FOUR_CATEGORY_MD
from ocr_helper import get_engine

# 启动时加载一次模型，避免每次请求重复加载。
# 默认使用 v8 厨余果皮/果核边界专项迭代权重（split_v7_food 簇级去重划分，4685 张；
# 605 张独立测试集准确率 93.55%、宏 F1 0.9368；用户反馈集 7/7，外部 48/52、未见 23/26）。
# v7 玻璃/塑料边界权重为 best_model_v7.pth；如需切换其他权重，可设置环境变量 GARBAGE_CKPT。
# 权重选择：环境变量 GARBAGE_CKPT 显式指定；未设置时由 predict 自动按
# v8 → v3 → best_model 顺序探测存在的权重（详见 predict._resolve_ckpt）。
_ckpt_arg = os.environ.get("GARBAGE_CKPT")
CKPT_PATH = _resolve_ckpt(_ckpt_arg)
model, classes, device = load_model(CKPT_PATH)
print(f"[启动] 已加载权重：{CKPT_PATH}（类别数 {len(classes)}，设备 {device}）")

# 预热 OCR 引擎（首次初始化需加载 ONNX 模型，约 1~2 秒），避免第一次点击时等待
try:
    get_engine()
    OCR_READY = True
except Exception as exc:  # OCR 不可用时仍可纯视觉运行
    OCR_READY = False
    print(f"[提示] OCR 引擎预热失败，将仅使用视觉模型：{exc}")

# 融合决策模式 -> 网页上的中文标签
MODE_LABEL = {
    "no_text": "未检测到文字",
    "no_keyword": "文字无类别关键词",
    "agree": "视觉与文字一致",
    "ocr_override": "文字证据纠偏",
    "vision_keep": "视觉高置信维持",
    "weak_only": "弱文字线索参考",
}


def recognize(image_path):
    if image_path is None:
        return "请先上传一张垃圾图片。", "", ""

    out = predict_with_ocr(
        image_path, model=model, classes=classes, device=device, topk=3
    )
    final = out["final"]
    ocr = out["ocr"]
    visual = out["visual_top3"]
    fused = out["fused_top3"]

    # 纯视觉 Top3
    vis_lines = "\n".join(
        f"- {r['name_cn']}（{r['name_en']}）：{r['prob'] * 100:.2f}%"
        for r in visual
    )
    # 视觉 + OCR 温和融合后的 Top3（展示文字如何影响概率分布）
    fus_lines = "\n".join(
        f"- {r['name_cn']}（{r['name_en']}）：{r['prob'] * 100:.2f}%"
        for r in fused
    )

    # OCR 文字证据块
    if ocr["ocr_text"].strip():
        ocr_lines = "\n".join(
            f"- {text}（{score * 100:.0f}%）" for text, score in ocr["ocr_lines"]
        )
        if ocr["trigger_words"]:
            trig = "、".join(ocr["trigger_words"])
            ocr_block = (
                f"**📝 OCR 识别到的文字：**\n{ocr_lines}\n\n"
                f"**命中的类别强标识词：** {trig}"
            )
        else:
            ocr_block = (
                f"**📝 OCR 识别到的文字：**\n{ocr_lines}\n\n"
                f"（未命中明确的类别关键词，仅作展示）"
            )
        ocr_raw = ocr["ocr_text"]
    else:
        ocr_block = "**📝 OCR 文字识别：** 未识别到可用于分类的文字，以视觉模型为准。"
        ocr_raw = "（未识别到文字）"

    mode_tag = MODE_LABEL.get(ocr["mode"], ocr["mode"])
    detail = (
        f"### 识别结果：{final['name_cn']}（{final['name_en']}）\n\n"
        f"**所属大类：{final['category']}**\n\n"
        f"**投放建议：** {final['advice']}\n\n"
        f"**🔍 视觉 + 文字融合判定（{mode_tag}）：** {ocr['reason']}\n\n"
        f"{ocr_block}\n\n"
        f"**视觉模型 Top3：**\n{vis_lines}\n\n"
        f"**融合后 Top3：**\n{fus_lines}"
    )
    return detail, final["category"], ocr_raw


with gr.Blocks(title="垃圾分类识别系统") as demo:
    gr.Markdown(
        "# 🗑️ 垃圾分类识别系统\n"
        "**当前模型：v8 厨余果皮/果核边界专项迭代权重**（在 v7 基础上扩充香蕉皮/苹果核/果皮等厨余样本至 4685 张、split_v7_food 划分；605 张独立测试集准确率 93.55%、宏 F1 0.9368；用户反馈集 7/7，外部 48/52、未见 23/26）。\n"
        "上传一张垃圾图片，系统先用 CNN 视觉模型识别类别，再用 **OCR 文字识别**读取药品盒、"
        "易拉罐、外卖餐盒、纸箱等包装上的产品类型文字，两者融合给出所属大类、投放建议与判定依据。\n"
        "**支持 10 类**：纸板、纸张、塑料、玻璃、金属、织物/旧衣鞋包、厨余垃圾、电池、废药品/药品包装、其他垃圾，"
        "对齐国内现行主流四大类——♻️ 可回收物（纸板/纸张/塑料/玻璃/金属/织物）、"
        "🍎 厨余垃圾（湿垃圾）、☣️ 有害垃圾（充电/纽扣/蓄电池等电池、废药品及其包装物）、🗑️ 其他垃圾（干垃圾）。\n"
        "电池按类型分流：充电/纽扣/蓄电池等归有害垃圾，普通一次性干电池多数地区归其他垃圾；"
        "过期药品及药盒/药瓶/药片等包装归有害垃圾（可投药店过期药回收箱），详见下方映射表。\n"
        "**OCR 辅助说明**：视觉模型始终是主分类器；仅当 OCR 读到“国药准字/胶囊/易拉罐/餐盒/可微波/纸箱”等"
        "强标识文字、且视觉置信度不足时才用文字纠偏，避免包装上的无关文字误导。\n"
        "**多尺度复核（TTA）**：默认采用「整图锚定门控」——整图 Top1 置信度 ≥0.90 时直接采用整图结果（高置信主体不被局部裁剪稀释），"
        "低于 0.90 才对整图与中心、四角共 6 个视图分别识别并平均概率，兼顾小目标（透明袋内胶囊、密集废笔堆）与高置信图稳定性；"
        "该门控在 v24 权重下曾使 50 张外部回归达到 50/50（无 TTA 整图口径 49/50）；v3 簇级去重协议下为 49/50（24 张未见实拍 24/24，唯一回退为曾作增强种子的已见图）；玻璃—塑料专项 v7 权重下为 45/50（未见 24 张 20/24），回退集中在户外透明/磨砂玻璃与 PET 塑料的材质边界，详见课程报告 4.11 节。（v23 曾默认全局 6 视图平均，v24 补污染餐盒样本后发现其会把"
        "高置信的干茶叶整图拉向局部裁剪类别，故改为整图锚定门控；命令行可用 --no-tta 关闭，predict_probs(tta_thr=None) 可恢复全局平均。）"
    )
    with gr.Row():
        with gr.Column():
            input_image = gr.Image(type="filepath", label="上传垃圾图片")
            submit_btn = gr.Button("开始识别", variant="primary")
        with gr.Column():
            output_detail = gr.Markdown(label="识别详情")
            output_category = gr.Textbox(label="所属大类", interactive=False)
            output_ocr = gr.Textbox(
                label="OCR 识别原文（辅助证据）", lines=3, interactive=False
            )

    submit_btn.click(
        fn=recognize,
        inputs=input_image,
        outputs=[output_detail, output_category, output_ocr],
    )

    with gr.Accordion("📋 国内四大类分类标准映射表（点击展开）", open=False):
        gr.Markdown(FOUR_CATEGORY_MD)


if __name__ == "__main__":
    # GRADIO_SHARE=1 时通过 Gradio 内置隧道生成公网临时链接（https://xxxx.gradio.live），
    # 他人浏览器打开即可使用、无需下载；默认仅监听本机 127.0.0.1。
    share = os.environ.get("GRADIO_SHARE", "0") == "1"
    demo.launch(share=share)
