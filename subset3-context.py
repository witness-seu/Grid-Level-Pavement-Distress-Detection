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
complete_normal_excel_path = "./data/complete_normal.xlsx"
center_normal_surround_excel_path = "./data/surrounding_distress.xlsx"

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
fpr_complete_normal_excel_path = os.path.join(
    report_folder,
    f"{report_folder_name}_误报率_完全正常.xlsx"
)
fpr_center_normal_surround_excel_path = os.path.join(
    report_folder,
    f"{report_folder_name}_误报率_中心正常周围有病害.xlsx"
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
# 4. CoT instructions and output examples
# =========================
def get_cot_instruction(cot_mode):
    if cot_mode == "none":
        return """
[Analysis requirements]
Do not output the analysis process. Output only the final JSON.
"""

    if cot_mode == "sequential":
        return """
[Analysis requirements: Sequential CoT]
For each image, first perform a brief sequential analysis and review, and then output JSON.

Step 1: Confirm the target region

First locate the red rectangular box. The area inside the red box is the central 1×1 target grid, and the area outside the red box is used only as context.
All subsequent distress judgments and final labels apply only to the area inside the red box.
You may observe whether a distress outside the red box is continuous with the structure inside the red box to help judge ambiguous distress inside the red box, but a distress that exists only outside the red box must not be included in the label.

Step 2: Judge in priority order

1. First judge pothole:
Local holes, material loss, small pits, shallow pits, broken edges, or surface damage indicate potholes;
Dark damaged spots, bright damaged spots, gray-white damaged spots, or irregular local damage should also be considered as potholes;
Potholes may be very shallow, very small, have blurred boundaries, or show only a partial edge;

2. Then judge strip patching:
Bright white, gray-white, black, or otherwise discolored artificial band-shaped regions indicate strip patching;
Relatively regular boundaries, relatively stable width, and material different from the surroundings indicate strip patching;
Even if only a small segment of repair material, edge repair, or local band-shaped overlay appears in the local patch, strip patching should still be labeled;
If there are only scattered bright spots, ordinary particles, or non-band-shaped texture, do not label strip patching.

3. Finally, judge longitudinal cracking:
Real dark lines, dark traces, intermittent lines, or curved cracks running vertically or approximately vertically indicate longitudinal cracking;
Longitudinal cracking can be short, thin, shallow, curved, intermittent, or visible only at the edge of the local patch;
If it is only a broken pothole edge, ordinary texture, or shadow edge, do not label longitudinal cracking;
If an independent vertical crack exists beside a pothole or repair, longitudinal cracking should also be labeled.

Step 3: Necessary review

Before outputting JSON, review in order:
1. Whether inconspicuous pothole features such as shallow pits, small pits, dark potholes, or bright damaged spots have been missed.
2. Whether ordinary particles, noise, or simple grayscale variation have been misclassified as potholes.
3. Whether strip patching with only a small visible segment or unclear boundary has been missed.
4. Whether short, intermittent, or faint longitudinal cracks have been missed.
5. Whether repair boundaries, particle arrangements, ambiguous dark bands, or pothole edges have been misclassified as longitudinal cracks.
6. Whether pothole + strip patching, pothole + longitudinal cracking, or strip patching + longitudinal cracking coexist.
7. If it is difficult to judge, do not force a single-label choice; multiple labels, i.e. coexistence of multiple classes, are allowed.
8. If pothole, strip patching, and longitudinal cracking all lack sufficient visible evidence inside the red box, output 0 for all three classes; even if distress exists outside the red box, it must not change the result.
9. Whether a distress existing only outside the red box has been incorrectly assigned to the central target grid; if there is no corresponding distress evidence inside the red box, that class must be output as 0.

Special reminders:
1. No more than 5 sentences for each image.
2. Each sentence must contain no more than 20 characters.
3. Write only the key judgments.
4. Output JSON immediately after the analysis.
"""

    if cot_mode == "contrastive":
        return """
"""

    raise ValueError(f"未知 cot_mode: {cot_mode}")


def get_cot_output_demo(cot_mode):
    if cot_mode == "none":
        return """
Please output strictly in the following format:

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
Please output strictly in the following format:

Analysis
00000000-00000001-1-5: First confirm the red box. Local material loss and breakage are visible inside the red box; label pothole. The area outside the box is used only as context. Review finds no strip patching or longitudinal cracking.
00000000-00000002-3-13: First confirm the red box. A shallow pit and an irregular damaged spot are visible inside the red box; label pothole. The area outside the box is used only to assist judgment. Review excludes ordinary texture.
00000000-00000003-8-11: First confirm the red box. No target distress is visible either in the whole image or inside the red box. Exclude pothole, strip patching, and longitudinal cracking.
00000000-00000004-12-18: First confirm the red box. Pothole-like damage is visible outside the red box, but no material loss, hole, or broken-edge evidence is visible inside the red box. Output 0 for all three classes for the central target grid.
00000000-00000005-19-34: First confirm the red box. At first, a dark damaged spot outside the box is mistaken for a pothole in the center; after reviewing the red box, the damage is found not to enter the central target grid, so pothole is corrected to 0. There is no distress of the three classes inside the red box.
00000000-00000006-20-7: First confirm the red box. Continuous strip patching is visible outside the box and extends into the red box. Clear artificial band-shaped evidence is visible inside the red box, so label strip patching. Review excludes pothole and longitudinal cracking.
00000000-00000007-6-18: First confirm the red box. Local material loss and breakage are visible inside the red box, together with an independent longitudinal crack; label pothole and longitudinal cracking. The area outside the box is used only to assist continuity judgment.
00000000-00000008-9-29: First confirm the red box. An artificial band-shaped region is visible inside the red box, together with an independent longitudinal dark line; label strip patching and longitudinal cracking. Review excludes pothole.

JSON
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
    "strip_patch": 0,
    "longitudinal_crack": 0
  },
  {
    "image_name": "00000000-00000004-12-18",
    "pothole": 0,
    "strip_patch": 0,
    "longitudinal_crack": 0
  },
  {
    "image_name": "00000000-00000005-19-34",
    "pothole": 0,
    "strip_patch": 0,
    "longitudinal_crack": 0
  },
  {
    "image_name": "00000000-00000006-20-7",
    "pothole": 0,
    "strip_patch": 1,
    "longitudinal_crack": 0
  },
  {
    "image_name": "00000000-00000007-6-18",
    "pothole": 1,
    "strip_patch": 0,
    "longitudinal_crack": 1
  },
  {
    "image_name": "00000000-00000008-9-29",
    "pothole": 0,
    "strip_patch": 1,
    "longitudinal_crack": 1
  }
]
"""

    if cot_mode == "contrastive":
        return """
"""

    raise ValueError(f"未知 cot_mode: {cot_mode}")

# =========================
# 5. System prompt
# =========================
def get_feature_instruction(feature_mode):
    if feature_mode == "use":
        return """
1. Pothole:
Definition:
Local pavement-surface damage, material loss, holes, small pits, shallow pits, damaged spots, or depressed areas.
Visual features:
Local holes; obvious material loss; small or shallow pits; broken edges; local surface damage; dark irregular damaged spots;
Bright or gray-white damaged spots; a local sense of depression; clearly disrupted local texture; a partially visible pothole edge; a slight sense of depression.
Notes:
Label pothole if any of the following appears:
A local hole or material loss; a small pit, shallow pit, or sense of depression; broken edges or irregular gaps; local surface damage;
Irregular dark, bright, or gray-white damaged spots; clearly disrupted local texture that does not resemble normal uniform pavement particles; a slight sense of depression.
A pothole does not need to be deep. It does not need to have a complete boundary. It does not need to have a regular shape. It may be very small, very shallow, or very ambiguous.
If band-shaped artificial traces or longitudinal cracks exist beside the damaged area, continue to judge strip patching and longitudinal cracking; do not output only pothole.

2. Strip patching:
Definition:
An elongated band-shaped, strip-shaped, or locally band-shaped region formed by artificial filling, sealing, grouting, or overlay.
Visual features:
Bright white artificial band; gray-white artificial overlay; black strip; relatively straight or regular boundary; relatively stable width;
Material or texture clearly different from the surrounding pavement; a repair band with only a small segment visible; an artificial band-shaped region at the image edge.
Notes:
Label strip patching if any of the following appears:
Bright white or gray-white band-shaped region; black or otherwise discolored band-shaped region; artificial overlay with regular boundaries; elongated region with relatively stable width;
Traces of sealing, grouting, or repair material; a local repair band visible at the edge of the local patch.
Strip patching does not need to appear completely. It does not need to be very long. It does not require a fixed direction.
Strip patching may be transverse, longitudinal, diagonal, or appear only in one corner of the local patch.
Do not label scattered bright spots, ordinary particles, or non-band-shaped noise as strip patching.
If an independent longitudinal crack exists within or beside the repair region, also label longitudinal cracking.
The surface of strip patching may deteriorate again; if a damaged spot is also present, pothole may also be labeled.

3. Longitudinal cracking:
Definition:
A real cracking structure extending vertically or approximately vertically in the local patch.
Visual features:
A thin dark line running vertically; a dark trace running approximately vertically; an intermittent longitudinal crack with a consistent direction;
A short longitudinal crack; a faint longitudinal crack; a curved crack whose overall direction is approximately longitudinal; a segment of longitudinal crack visible only at the edge of the local patch; an independent real crack beside a pothole or repair.
Notes:
Label longitudinal cracking if any of the following appears:
Real cracking running vertically; a dark or black crack running approximately vertically; an intermittent crack with a consistent direction; a short, faint, or edge-located longitudinal crack;
An independent irregular crack beside a pothole or repair.
Longitudinal cracking does not need to run through the entire image. It does not need to be very long.
Longitudinal cracking may be short, thin, shallow, or intermittent.
Do not label ordinary granular texture, random noise, shadow edges, or water-stain edges as longitudinal cracking.
A broken pothole edge must not automatically be treated as longitudinal cracking; an independent vertical cracking structure must be visible.
If strip-patching or pothole features appear beside a longitudinal crack, also label strip patching or pothole.
"""

    if feature_mode == "none":
        return ""

    raise ValueError(f"未知 feature_mode: {feature_mode}")


analysis_prompt = f"""
You are a multi-label pavement distress recognition assistant for local pavement grids.
Your task is to determine whether the specified distress types are present within the central 1×1 target grid marked by the red rectangular box in each input image.
The input image contains the central target grid and its surrounding contextual regions. The red rectangular box marks the only central target grid for which labels should be output; regions outside the red box are used only to provide contextual information and are not directly included in the labels.
When making judgments, you may use regions outside the red box to help understand distress morphology, continuity, and local boundaries, but the final output must be based entirely on distress evidence within the central target grid inside the red box.

[Recognition classes]
The following distress labels must be recognized:
{model_disease_labels}

[Task rules]
1. First confirm the location of the red rectangular box. The area inside the red box is the only central 1×1 target grid that needs to be judged.
2. Each distress class must be judged independently. The central target grid may contain one distress, multiple distresses, or none of the target distresses.
3. If clear evidence of a distress class exists inside the red box, output 1 for that class.
4. If a distress class appears only outside the red box, or there is no corresponding evidence inside the red box, output 0 for that class.
5. Distresses outside the red box may be used only as contextual assistance. Do not label the central target grid with a distress class merely because that distress exists in a neighboring region.
6. If a distress extends from outside the red box into the red box, it may be judged according to the evidence inside the red box as long as corresponding distress evidence is visible there.
7. If none of the three distress classes is present inside the red box, output 0 for all three classes, even if distress exists outside the red box.
8. If exemplar images and correct labels are provided, refer to the annotation style of the exemplar images when making judgments.
9. If distress features and a chain-of-thought are provided, refer to the features and follow the specified reasoning approach.
10. Distresses in local patches may be incomplete, ambiguous, or have unclear boundaries. Do not miss them merely because they occupy a small area.
11. Pay attention to inconspicuous pothole cases such as shallow pits, dark pits, bright damaged spots, broken edges, and small-area material loss; if the criteria are met, pothole must be labeled.
12. Increase observation sensitivity for short cracks, shallow cracks, and inconspicuous patching.

13. Regardless of whether sequential analysis or contrastive analysis is used, the prediction must be reviewed before outputting JSON.

{get_feature_instruction(feature_mode)}
{get_cot_instruction(cot_mode)}

[Output requirements]
1. If cot_mode is "none", output only JSON or a JSON list.
2. If cot_mode is not "none", first output a brief Analysis section, followed by the JSON section.
3. The JSON must be valid JSON or a valid JSON list.
4. Output one record for each image.
5. The "image_name" field must exactly match the image name provided in the input.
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
        pass

    # Prefer parsing content after the explicit JSON section marker.
    json_pos = text.rfind("JSON")
    search_text = text[json_pos + 4:] if json_pos != -1 else text

    # Try a JSON list first.
    start = search_text.find("[")
    end = search_text.rfind("]")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(search_text[start:end + 1])
        except json.JSONDecodeError:
            pass

    # Then try a single JSON object.
    start = search_text.find("{")
    end = search_text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(search_text[start:end + 1])
        except json.JSONDecodeError:
            pass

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
            "text": f"This is an exemplar image. image_name: {image_name}. The area inside the red rectangular box is the central 1×1 target grid, and the area outside the red box provides context only. The correct labels correspond only to the central target grid inside the red box: {json.dumps(label_dict, ensure_ascii=False)}"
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
[Important reminder]
1. In the JSON, the "image_name" field
must strictly use the original image name provided for the image to be recognized.

2. Do not use:
img001, img002, example image names, exemplar image names, or self-invented image names.

3. Only the following image names to be recognized may be used:
{batch_image_names}

4. The distress labels in the example JSON are used only to demonstrate the output format. The 0 and 1 values in the example do not represent the true distress distribution and must not be copied directly.

5. Each image to be recognized is independent and must be recognized anew each time.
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
                raise ValueError(f"模型返回结果缺少图名：{missing_names}")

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

# =========================
# 2. 所有中心正常样本
# =========================
normal_gt_df = gt_df[
    (gt_df[disease_labels] == 0).all(axis=1)
].copy()

if len(normal_gt_df) == 0:
    print("总标签中没有找到三类标签均为 0 的正常样本。")
else:
    normal_fpr_df = calculate_false_positive_rate(
        pred_df,
        normal_gt_df
    )
    normal_fpr_df.to_excel(
        fpr_normal_excel_path,
        index=False
    )
    print(f"所有中心正常样本数量：{len(normal_gt_df)}")
    print(f"正常样本总体误报率已保存：{fpr_normal_excel_path}")


# =========================
# 3. 完全正常样本
# =========================
complete_normal_df = pd.read_excel(complete_normal_excel_path)
complete_normal_df["图名"] = complete_normal_df["图名"].astype(str)

complete_normal_gt_df = gt_df[
    gt_df["图名"].isin(complete_normal_df["图名"])
].copy()

if len(complete_normal_gt_df) == 0:
    print("没有匹配到完全正常样本。")
else:
    complete_normal_fpr_df = calculate_false_positive_rate(
        pred_df,
        complete_normal_gt_df
    )

    complete_normal_fpr_df.to_excel(
        fpr_complete_normal_excel_path,
        index=False
    )

    print(f"完全正常样本数量：{len(complete_normal_gt_df)}")
    print(f"完全正常样本误报率已保存：{fpr_complete_normal_excel_path}")


# =========================
# 4. 中心正常、周围有病害样本
# =========================
center_normal_surround_df = pd.read_excel(
    center_normal_surround_excel_path
)
center_normal_surround_df["图名"] = (
    center_normal_surround_df["图名"].astype(str)
)

center_normal_surround_gt_df = gt_df[
    gt_df["图名"].isin(center_normal_surround_df["图名"])
].copy()

if len(center_normal_surround_gt_df) == 0:
    print("没有匹配到中心正常、周围有病害样本。")
else:
    center_normal_surround_fpr_df = calculate_false_positive_rate(
        pred_df,
        center_normal_surround_gt_df
    )

    center_normal_surround_fpr_df.to_excel(
        fpr_center_normal_surround_excel_path,
        index=False
    )

    print(
        f"中心正常、周围有病害样本数量："
        f"{len(center_normal_surround_gt_df)}"
    )
    print(
        f"中心正常、周围有病害样本误报率已保存："
        f"{fpr_center_normal_surround_excel_path}"
    )

print(f"全部图片指标已保存：{metrics_all_excel_path}")
print(f"模型原始输出 TXT 已保存：{raw_output_txt_path}")
print(f"实验配置 TXT 已保存：{config_txt_path}")