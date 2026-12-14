import os
import glob
import json
import base64
import time
import pandas as pd

from openai import OpenAI

client = OpenAI(
    base_url="https://api.gemai.cc/v1",
    api_key=os.environ["VLM_API_KEY"]
)

# =========================
# 2. 路径配置
# =========================
dataset_name = "subset3"

image_folder = "./data/query_images"
report_folder = "./results"
os.makedirs(report_folder, exist_ok=True)

label_excel_path = "./data/labels.xlsx"
example_folder = "./data/exemplars"
example_excel_path = "./data/exemplar_labels.xlsx"

# =========================
# 2.1 实验开关
# =========================
# Original endpoint identifiers provided by Hakimi API.

MODEL_ENDPOINTS = {
    "VLM1": "[福利]gemini-3.5-flash",
    "VLM2": "[福利]gemini-3.8-flash"
}

model_name = MODEL_ENDPOINTS["VLM2"]
temperature_value = 0.1
max_tokens_value = 60000
batch_size = 15

max_retry_times = 3
retry_sleep_seconds = 5

cot_mode = "sequential"
# 可选：
# "none"          不使用 CoT
# "sequential"    顺序分析 CoT
# "contrastive"   对比分析 CoT
example_mode = "use"
# 可选：
# "use"   使用范本图片
# "none"  不使用范本图片
feature_mode = "use"
# 可选：
# "use"   使用病害特征
# "none"  不使用病害特征

# Excel 文件名统一加上总结果文件夹名称
report_folder_name = os.path.basename(os.path.normpath(report_folder))

prediction_excel_path = os.path.join(
    report_folder,
    f"{report_folder_name}_模型识别结果.xlsx"
)
metrics_all_excel_path = os.path.join(
    report_folder,
    f"{report_folder_name}_指标_全部图片.xlsx"
)
fpr_normal_excel_path = os.path.join(
    report_folder,
    f"{report_folder_name}_误报率_正常样本.xlsx"
)

raw_output_txt_path = os.path.join(report_folder, f"模型原始输出.txt")
config_txt_path = os.path.join(
    report_folder,
    "实验配置.txt"
)

# =========================
# 3. 病害类别
# =========================
disease_labels = [
    "坑槽","条状修补", "纵向裂缝"
]

# Model-visible English keys. Excel columns and metric columns remain Chinese.
model_label_map = {
    "坑槽": "pothole",
    "条状修补": "strip_patch",
    "纵向裂缝": "longitudinal_crack"
}
model_disease_labels = [model_label_map[label] for label in disease_labels]
model_image_key = "image_name"

# =========================
# 4. CoT 指令与输出示例
# =========================
def get_cot_instruction(cot_mode):
    if cot_mode == "none":
        return """
Analysis requirement:
Do not output the analysis process. Output only the final JSON.
"""

    if cot_mode == "sequential":
        return """
Sequential analysis requirement:
For each image, first perform a brief sequential analysis and review, then output JSON.

Step 1: Judge in priority order

1. Judge pothole first:
Mark pothole for a local hole, missing material, small pit, shallow pit, broken edge, or surface damage;
Dark damaged spots, bright damaged spots, gray-white damaged spots, or irregular local damage should also be considered pothole;
pothole may be very shallow, very small, have a blurry boundary, or show only a partial edge;

2. Judge strip_patch next:
Mark strip_patch for bright white, gray-white, black, or different-color artificial band-like areas;
Mark strip_patch when the boundary is relatively regular, the width is relatively stable, or the material differs from the surrounding pavement;
Even a short visible repair segment, edge repair material, or partial band-like covering in the cropped patch should be marked as strip_patch;
Do not mark strip_patch for scattered bright spots, ordinary particles, or non-band-like texture.

3. Judge longitudinal_crack last:
Mark longitudinal_crack for a real black line, dark line, discontinuous line, or curved crack running up-down or near up-down;
longitudinal_crack may be short, thin, faint, curved, discontinuous, or only visible at the cropped-patch edge;
Do not mark longitudinal_crack if it is only a broken pothole edge, ordinary texture, or a shadow edge;
If there is an independent up-down crack beside a pothole or repair, also mark longitudinal_crack.

Step 2: Required review

Before outputting JSON, review in order:
1. Check whether inconspicuous pothole features such as shallow pits, small pits, dark potholes, or bright damaged spots were missed.
2. Check whether ordinary particles, noise, or simple gray-level changes were falsely marked as pothole.
3. Check whether a short visible segment or an unclear-boundary strip_patch was missed.
4. Check whether short, discontinuous, or faint longitudinal_crack was missed.
5. Check whether repair boundaries, particle arrangements, blurry dark bands, or pothole edges were falsely marked as longitudinal_crack.
6. Check whether pothole + strip_patch, pothole + longitudinal_crack, or strip_patch + longitudinal_crack coexist.
7. If difficult to judge, do not force a single label; multiple labels are allowed, meaning multiple categories may coexist.
8. If pothole, strip_patch, and longitudinal_crack all lack sufficient visible evidence, output 0 for all three; do not forcibly retain any distress.

Special reminders:
1. At most 5 sentences per image;
2. Each sentence must not exceed 20 words;
3. Only write key judgments;
4. Output JSON immediately after the analysis.
"""

    if cot_mode == "contrastive":
        return """
"""

    raise ValueError(f"未知 cot_mode: {cot_mode}")


def get_cot_output_demo(cot_mode):
    if cot_mode == "none":
        return """
Output exactly in this format:

[
  {
    "image_name": "00000000-00000001",
    "pothole": 0,
    "longitudinal_crack": 1,
    "strip_patch": 1
  }
]
"""

    if cot_mode == "sequential":
        return """
Output exactly in this format:

Analysis:
00000000-00000001-1-5: A dark damaged spot is visible first, so mark pothole. No band-like repair material is visible. Noise is excluded after review.
00000000-00000002-3-13: A bright local damaged area is visible, so mark pothole. The boundary is incomplete. An ordinary bright spot is excluded after review.
00000000-00000003-8-11: A gray-white band-like area is visible, so mark strip_patch. No longitudinal_crack is visible. pothole is excluded after review.
00000000-00000004-19-34: A different-color band is visible at the edge, so mark strip_patch. Its width is relatively stable. Ordinary texture is excluded after review.
00000000-00000005-20-7: An up-down dark line is visible, so mark longitudinal_crack. No damaged spot is visible. pothole is excluded after review.
00000000-00000006-6-18: A faint longitudinal crack is visible, so mark longitudinal_crack. No repair band is visible. Noise is excluded after review.
00000000-00000007-10-22: Local missing material and breakage are visible, so mark pothole. No independent longitudinal crack is visible beside it. Review completed.
00000000-00000008-4-16: Irregular gray-white damage is visible, so mark pothole. It is not a regular band-like area. strip_patch is excluded after review.
00000000-00000006-7-18: Damage is present inside a band-like repair, so mark strip_patch and pothole. No longitudinal_crack is visible after review.
00000000-00000007-15-23: An up-down crack is present beside a damaged spot, so mark pothole and longitudinal_crack. Ordinary texture is excluded after review.
00000000-00000008-9-29: A longitudinal black line is present beside a regular bright band, so mark strip_patch and longitudinal_crack. pothole is excluded after review.
00000000-00000009-12-18: No clear pothole is visible. No artificial band-like repair is visible. No real longitudinal cracking is visible. All three are excluded.

JSON:
[
  {
    "image_name": "00000000-00000001-1-5",
    "pothole": 1,
    "strip_patch": 0,
    "longitudinal_crack": 0
  },
  {
    "image_name": "00000000-00000002-3-13",
    "pothole": 1,
    "strip_patch": 0,
    "longitudinal_crack": 0
  },
  {
    "image_name": "00000000-00000003-8-11",
    "pothole": 0,
    "strip_patch": 1,
    "longitudinal_crack": 0
  },
  {
    "image_name": "00000000-00000004-19-34",
    "pothole": 0,
    "strip_patch": 1,
    "longitudinal_crack": 0
  },
  {
    "image_name": "00000000-00000005-20-7",
    "pothole": 0,
    "strip_patch": 0,
    "longitudinal_crack": 1
  },
  {
    "image_name": "00000000-00000006-6-18",
    "pothole": 0,
    "strip_patch": 0,
    "longitudinal_crack": 1
  },
  {
    "image_name": "00000000-00000007-10-22",
    "pothole": 1,
    "strip_patch": 0,
    "longitudinal_crack": 0
  },
  {
    "image_name": "00000000-00000008-4-16",
    "pothole": 1,
    "strip_patch": 0,
    "longitudinal_crack": 0
  },
  {
    "image_name": "00000000-00000006-7-18",
    "pothole": 1,
    "strip_patch": 1,
    "longitudinal_crack": 0
  },
  {
    "image_name": "00000000-00000007-15-23",
    "pothole": 1,
    "strip_patch": 0,
    "longitudinal_crack": 1
  },
  {
    "image_name": "00000000-00000008-9-29",
    "pothole": 0,
    "strip_patch": 1,
    "longitudinal_crack": 1
  },
  {
    "image_name": "00000000-00000009-12-18",
    "pothole": 0,
    "strip_patch": 0,
    "longitudinal_crack": 0
  }
]
"""

    if cot_mode == "contrastive":
        return """
"""

    raise ValueError(f"未知 cot_mode: {cot_mode}")


# =========================
# 5. System 提示词
# =========================
def get_feature_instruction(feature_mode):
    if feature_mode == "use":
        return """
1. pothole:
Definition:
Local pavement surface failure, missing material, a hole, a small pit, a shallow pit, a damaged spot, or a depressed area.
Visual features:
local hole; obvious missing material; small or shallow pit; broken edge; local surface damage; irregular dark damaged spot;
bright or gray-white damaged spot; local pit-like appearance; clearly disrupted local texture; only a partial pothole edge visible; slight depressed appearance.
Notes:
Mark pothole if any of the following is present:
a local hole or missing material; a small pit, shallow pit, or pit-like appearance; a broken edge or irregular gap; local surface damage;
an irregular dark, bright, or gray-white damaged spot; clearly disrupted local texture that does not resemble normal uniform pavement particles; a slight depressed appearance.
pothole does not need to be deep. pothole does not need a complete boundary. pothole does not need a regular shape. pothole may be very small, very shallow, or very blurry.
If band-like artificial traces or longitudinal cracking appear beside the damaged region, continue judging strip_patch and longitudinal_crack; do not output only pothole.

2. strip_patch:
Definition:
A narrow strip-like, band-like, or partial band-like area formed by artificial filling, crack sealing, joint sealing, or covering.
Visual features:
bright white artificial band; gray-white artificial covering; black band; relatively straight or regular boundary; relatively stable width;
material or texture clearly different from the surrounding pavement; only a short visible segment of a repair band; an artificial band-like area at the image edge.
Notes:
Mark strip_patch if any of the following is present:
a bright white or gray-white band-like area; a black or different-color band-like area; artificial covering with a regular boundary; a narrow elongated area with relatively stable width;
crack sealing, joint sealing, or repair-material traces; a local repair band visible at the cropped-patch edge.
strip_patch does not need to appear completely. strip_patch does not need to be very long. strip_patch has no fixed direction.
strip_patch may be horizontal, vertical, diagonal, or only visible in one corner of the cropped patch.
Do not mark strip_patch for scattered bright spots, ordinary particles, or non-band-like noise.
If there is an independent longitudinal crack inside or beside the repair area, also mark longitudinal_crack.
The surface of strip_patch may become damaged again; if a damaged spot is also present, pothole may also be marked.

3. longitudinal_crack:
Definition:
A real cracking structure extending in the up-down direction or near the up-down direction in the cropped patch.
Visual features:
up-down thin black line; dark line near the up-down direction; discontinuous but directionally consistent longitudinal crack;
short longitudinal crack; faint longitudinal crack; curved crack that is overall near longitudinal; only a segment of longitudinal crack visible at the cropped-patch edge; an independent real crack beside a pothole or repair.
Notes:
Mark longitudinal_crack if any of the following is present:
real up-down cracking; black or dark crack near the up-down direction; discontinuous but directionally consistent crack; short, faint, or edge-visible longitudinal crack;
an independent irregular crack beside a pothole or repair.
longitudinal_crack does not need to cross the entire image. longitudinal_crack does not need to be long.
longitudinal_crack may be short, thin, faint, or discontinuous.
Do not mark longitudinal_crack for ordinary particle texture, random noise, shadow edges, or water-stain edges.
A broken pothole edge must not automatically be treated as longitudinal_crack; an independent up-down cracking structure must be visible.
If strip_patch or pothole features also appear beside longitudinal_crack, also mark strip_patch or pothole.
"""

    if feature_mode == "none":
        return ""

    raise ValueError(f"未知 feature_mode: {feature_mode}")

analysis_prompt = f"""
You are a pavement cropped-patch distress multi-label recognition assistant.
Your task is to recognize pavement distress in each input cropped road patch.
The input images are local patches cropped from larger road images. Their resolution is relatively low, and distress may appear only partially.
You only need to determine whether the specified distress types are present in the image.

Target distress labels:
{model_disease_labels}

Task rules:
1. Judge each distress category independently. A cropped patch may contain one distress, multiple distresses, or none of the target distresses.
2. If a distress type is present, output 1 for that category.
3. If a distress type is absent, output 0 for that category.
4. If none of the three distress types is present, output 0 for all three categories; do not force any distress to be selected merely to avoid an all-zero result.
5. If labeled exemplar images and correct labels are provided, use them to understand the annotation style.
6. If distress features and chain-of-thought instructions are provided, follow the features and reasoning method.
7. Distress in cropped patches may be incomplete, blurry, or have unclear boundaries. Do not miss a label merely because the visible area is small.
8. Pay attention to inconspicuous pothole cases such as shallow pits, dark pits, bright damaged spots, broken edges, or small areas of missing material; if the criteria are met, pothole must be marked.
9. Increase sensitivity for short cracks, faint cracks, and subtle repairs.
10. Before outputting JSON, complete the required review whether using sequential or contrastive analysis.

{get_feature_instruction(feature_mode)}
{get_cot_instruction(cot_mode)}

Output requirements:
1. If cot_mode is "none", output only a JSON object or JSON list.
2. If cot_mode is not "none", first output a brief Analysis section, then output the JSON section.
3. The JSON must be a valid JSON object or JSON list.
4. Each image must have one record.
5. The image name must exactly match the image name provided in the input.
6. When multiple images are provided, the output order must match the input order.
7. The JSON fields must include:
   "image_name", "pothole", "strip_patch", "longitudinal_crack".
"""

# =========================
# 6. 工具函数
# =========================
def encode_image(image_path):
    with open(image_path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def get_mime_type(image_path):
    ext = os.path.splitext(image_path)[1].lower()
    return "image/jpeg" if ext in [".jpg", ".jpeg"] else "image/png"


def extract_json(text):
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        start = text.find("[")
        end = text.rfind("]")
        if start != -1 and end != -1:
            return json.loads(text[start:end + 1])

        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end != -1:
            return json.loads(text[start:end + 1])

        raise ValueError("模型输出中没有找到合法 JSON")


def normalize_prediction(result, image_name):
    row = {"图名": image_name}
    for label in disease_labels:
        model_label = model_label_map[label]
        value = result.get(model_label, 0)
        row[label] = 1 if value in [1, "1", "yes", "present", True] else 0
    return row


def load_examples(example_folder, example_excel_path):
    if not os.path.exists(example_excel_path):
        return []

    example_df = pd.read_excel(example_excel_path)
    example_df["图名"] = example_df["图名"].astype(str)

    example_contents = []

    for _, row in example_df.iterrows():
        image_name = row["图名"]
        image_path = None

        for ext in [".png", ".jpg", ".jpeg"]:
            temp_path = os.path.join(example_folder, image_name + ext)
            if os.path.exists(temp_path):
                image_path = temp_path
                break

        if image_path is None:
            continue

        label_dict = {model_label_map[label]: int(row[label]) for label in disease_labels}

        base64_image = encode_image(image_path)
        mime_type = get_mime_type(image_path)

        example_contents.append({
            "type": "text",
            "text": (
                f"This is a labeled reference image. "
                f"image_name: {image_name}. "
                f"Correct labels: {json.dumps(label_dict, ensure_ascii=False)}"
            )
        })

        example_contents.append({
            "type": "image_url",
            "image_url": {
                "url": f"data:{mime_type};base64,{base64_image}"
            }
        })

    return example_contents

def calculate_metrics(pred_df, gt_df):
    # 如果有识别状态列，只统计成功识别的图片
    if "识别状态" in pred_df.columns:
        pred_df = pred_df[pred_df["识别状态"] == "success"].copy()

    merged = pd.merge(gt_df, pred_df, on="图名", suffixes=("_true", "_pred"))

    if len(merged) == 0:
        raise ValueError("没有成功识别的图片，无法计算指标。")
    metrics = []

    for label in disease_labels:
        y_true = merged[f"{label}_true"].astype(int)
        y_pred = merged[f"{label}_pred"].astype(int)

        tp = int(((y_true == 1) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())
        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        fn = int(((y_true == 1) & (y_pred == 0)).sum())

        support = tp + fn

        accuracy = (tp + tn) / len(merged)
        precision = tp / (tp + fp) if (tp + fp) > 0 else 0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0
        f1 = (
            2 * precision * recall / (precision + recall)
            if (precision + recall) > 0 else 0
        )

        metrics.append({
            "病害类型": label,
            "TP": tp,
            "TN": tn,
            "FP": fp,
            "FN": fn,
            "Support": support,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1": f1
        })

    metrics_df = pd.DataFrame(metrics)

    metric_cols = [
        "Accuracy",
        "Precision",
        "Recall",
        "F1"
    ]

    # ========= 宏观平均 =========
    macro = {
        "病害类型": "宏观平均",
        "TP": "",
        "TN": "",
        "FP": "",
        "FN": "",
        "Support": metrics_df["Support"].sum()
    }

    for col in metric_cols:
        macro[col] = metrics_df[col].mean()

    # ========= 微观平均 =========
    total_tp = int(metrics_df["TP"].sum())
    total_tn = int(metrics_df["TN"].sum())
    total_fp = int(metrics_df["FP"].sum())
    total_fn = int(metrics_df["FN"].sum())

    micro_precision = (
        total_tp / (total_tp + total_fp)
        if (total_tp + total_fp) > 0 else 0
    )
    micro_recall = (
        total_tp / (total_tp + total_fn)
        if (total_tp + total_fn) > 0 else 0
    )
    micro_f1 = (
        2 * micro_precision * micro_recall / (micro_precision + micro_recall)
        if (micro_precision + micro_recall) > 0 else 0
    )
    micro_accuracy = (
        (total_tp + total_tn)
        / (total_tp + total_tn + total_fp + total_fn)
        if (total_tp + total_tn + total_fp + total_fn) > 0 else 0
    )

    micro = {
        "病害类型": "微观平均",
        "TP": total_tp,
        "TN": total_tn,
        "FP": total_fp,
        "FN": total_fn,
        "Support": total_tp + total_fn,
        "Accuracy": micro_accuracy,
        "Precision": micro_precision,
        "Recall": micro_recall,
        "F1": micro_f1
    }

    # ========= 加权平均 =========
    weighted = {
        "病害类型": "加权平均",
        "TP": "",
        "TN": "",
        "FP": "",
        "FN": "",
        "Support": metrics_df["Support"].sum()
    }

    total_support = metrics_df["Support"].sum()

    for col in metric_cols:
        weighted[col] = (
            (metrics_df[col] * metrics_df["Support"]).sum() / total_support
            if total_support > 0 else ""
        )

    metrics_df = pd.concat(
        [
            metrics_df,
            pd.DataFrame([macro]),
            pd.DataFrame([micro]),
            pd.DataFrame([weighted])
        ],
        ignore_index=True
    )

    return metrics_df


def calculate_false_positive_rate(pred_df, gt_df):
    # 如果有识别状态列，只统计成功识别的图片
    if "识别状态" in pred_df.columns:
        pred_df = pred_df[pred_df["识别状态"] == "success"].copy()

    merged = pd.merge(gt_df, pred_df, on="图名", suffixes=("_true", "_pred"))

    if len(merged) == 0:
        raise ValueError("没有成功识别的图片，无法计算误报率。")

    results = []
    total_fp = 0
    total_tn = 0

    for label in disease_labels:
        y_true = merged[f"{label}_true"].astype(int)
        y_pred = merged[f"{label}_pred"].astype(int)

        fp = int(((y_true == 0) & (y_pred == 1)).sum())
        tn = int(((y_true == 0) & (y_pred == 0)).sum())

        fpr = fp / (fp + tn) if (fp + tn) > 0 else 0

        results.append({
            "病害类型": label,
            "FP": fp,
            "TN": tn,
            "FPR": fpr
        })

        total_fp += fp
        total_tn += tn

    micro_fpr = (
        total_fp / (total_fp + total_tn)
        if (total_fp + total_tn) > 0 else 0
    )

    results.append({
        "病害类型": "总体微观",
        "FP": total_fp,
        "TN": total_tn,
        "FPR": micro_fpr
    })

    return pd.DataFrame(results)

# =========================
# 7. 批量识别图片
# =========================

image_paths = []
for ext in ["*.png", "*.jpg", "*.jpeg"]:
    image_paths.extend(glob.glob(os.path.join(image_folder, ext)))

image_paths = sorted(
    image_paths,
    key=lambda p: os.path.splitext(os.path.basename(p))[0]
)

with open(config_txt_path, "w", encoding="utf-8") as f:

    f.write(f"数据集：{dataset_name}\n")
    f.write(f"图片文件夹：{image_folder}\n")
    f.write(f"标签文件：{label_excel_path}\n")
    f.write(f"范本文件夹：{example_folder}\n")
    f.write(f"范本标签文件：{example_excel_path}\n\n")

    f.write(f"模型：{model_name}\n")
    f.write(f"temperature：{temperature_value}\n")
    f.write(f"max_tokens：{max_tokens_value}\n")
    f.write(f"batch_size：{batch_size}\n\n")

    f.write(f"cot_mode：{cot_mode}\n")
    f.write(f"example_mode：{example_mode}\n")
    f.write(f"feature_mode：{feature_mode}\n\n")

    f.write(f"图片数量：{len(image_paths)}\n")

if example_mode == "use":
    example_contents = load_examples(example_folder, example_excel_path)
elif example_mode == "none":
    example_contents = []
else:
    raise ValueError(f"未知 example_mode: {example_mode}")
all_results = []

for batch_start in range(0, len(image_paths), batch_size):
    batch_image_paths = image_paths[batch_start:batch_start + batch_size]
    batch_image_names = [
        os.path.splitext(os.path.basename(p))[0]
        for p in batch_image_paths
    ]

    print(f"正在识别批次：{batch_image_names}")

    batch_success = False
    last_error = None

    for attempt in range(1, max_retry_times + 1):
        try:
            print(f"第 {attempt} 次尝试识别该批次")

            user_content = example_contents.copy()

            user_content.append({
                "type": "text",
                "text": get_cot_output_demo(cot_mode)
            })

            user_content.append({
                "type": "text",
                "text":  f"""
Important instructions:

1. In the final JSON, the value of "image_name" must exactly match the original target image name.

2. Do not use:
img001, img002, example image names, reference image names, or invented image names.

3. You may only use the following target image names:
{batch_image_names}

4. The distress labels in the example JSON are only used to demonstrate the output format. The 0 and 1 values in the example do not represent the true distress distribution. Do not directly copy the example labels.

5. Each target image is independent and must be recognized anew.
"""
            })

            for image_path in batch_image_paths:
                image_name = os.path.splitext(os.path.basename(image_path))[0]
                base64_image = encode_image(image_path)
                mime_type = get_mime_type(image_path)

                user_content.append({
                    "type": "text",
                    "text": f"Target image. image_name: {image_name}"
                })

                user_content.append({
                    "type": "image_url",
                    "image_url": {
                        "url": f"data:{mime_type};base64,{base64_image}"
                    }
                })

            response = client.chat.completions.create(
                model=model_name,
                messages=[
                    {"role": "system", "content": analysis_prompt},
                    {"role": "user", "content": user_content}
                ],
                temperature=temperature_value,
                max_tokens=max_tokens_value
            )

            content = response.choices[0].message.content

            with open(raw_output_txt_path, "a", encoding="utf-8") as f:
                f.write("\n\n")
                f.write(content)
                f.write("\n\n")

            result = extract_json(content)

            if isinstance(result, dict):
                result = [result]

            result_map = {
                str(item[model_image_key]): item
                for item in result
                if isinstance(item, dict) and model_image_key in item
            }

            missing_names = [
                image_name
                for image_name in batch_image_names
                if image_name not in result_map
            ]

            if missing_names:
                raise ValueError(f"Model output is missing image names: {missing_names}")

            for image_name in batch_image_names:
                row = normalize_prediction(result_map[image_name], image_name)
                row["识别状态"] = "success"
                all_results.append(row)

            batch_success = True
            break

        except Exception as e:
            last_error = e
            print(f"批次识别失败：{batch_image_names}")
            print(f"错误：{e}")

            if attempt < max_retry_times:
                print(f"{retry_sleep_seconds} 秒后重试该批次...")
                time.sleep(retry_sleep_seconds)
            else:
                print("该批次已达到最大重试次数，将不计入指标。")

    if not batch_success:
        for image_name in batch_image_names:
            row = {"图名": image_name}
            for label in disease_labels:
                row[label] = pd.NA
            row["识别状态"] = "failed"
            all_results.append(row)

# =========================
# 8. 保存模型识别结果 Excel
# =========================
pred_df = pd.DataFrame(all_results)
columns = ["图名"] + disease_labels + ["识别状态"]
pred_df = pred_df[columns]
pred_df.to_excel(prediction_excel_path, index=False)

print(f"模型识别结果已保存：{prediction_excel_path}")

# =========================
# 9. 计算指标
# =========================
pred_df["图名"] = pred_df["图名"].astype(str)

# 1. 全部图片：宏观、微观、加权
gt_df = pd.read_excel(label_excel_path)
gt_df["图名"] = gt_df["图名"].astype(str)

metrics_df = calculate_metrics(pred_df, gt_df)
metrics_df.to_excel(metrics_all_excel_path, index=False)

# 2. 正常样本：自动从总标签中筛选三类标签均为 0 的图片，只计算误报率
normal_gt_df = gt_df[
    (gt_df[disease_labels] == 0).all(axis=1)
].copy()

if len(normal_gt_df) == 0:
    print("总标签中没有找到三类标签均为 0 的正常样本，跳过正常样本误报率计算。")
else:
    normal_fpr_df = calculate_false_positive_rate(
        pred_df,
        normal_gt_df
    )
    normal_fpr_df.to_excel(
        fpr_normal_excel_path,
        index=False
    )
    print(f"正常样本数量：{len(normal_gt_df)}")
    print(f"正常样本误报率已保存：{fpr_normal_excel_path}")

print(f"全部图片指标已保存：{metrics_all_excel_path}")
print(f"模型原始输出 TXT 已保存：{raw_output_txt_path}")
print(f"实验配置 TXT 已保存：{config_txt_path}")