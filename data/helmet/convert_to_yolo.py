import os
import csv
import ast
from PIL import Image

# =========================
# 配置区：按你的路径修改
# =========================
csv_path = r"helmet_detection.csv"          # 你的CSV文件路径
image_dir = r"images"                  # 图片文件夹
output_label_dir = r"labels"           # 输出YOLO标签文件夹

# 类别映射
# 如果只有 helmet 一个类别，就保持这样
class_mapping = {
    "helmet": 0,
    "no_helmet": 1
}

os.makedirs(output_label_dir, exist_ok=True)


def clamp(value, min_value=0.0, max_value=1.0):
    return max(min_value, min(value, max_value))


def convert_box_to_yolo(img_w, img_h, xtl, ytl, xbr, ybr):
    box_w = xbr - xtl
    box_h = ybr - ytl
    x_center = xtl + box_w / 2.0
    y_center = ytl + box_h / 2.0

    x_center /= img_w
    y_center /= img_h
    box_w /= img_w
    box_h /= img_h

    x_center = clamp(x_center)
    y_center = clamp(y_center)
    box_w = clamp(box_w)
    box_h = clamp(box_h)

    return x_center, y_center, box_w, box_h

# with open(csv_path, "r", encoding="utf-8") as f:
#     reader = csv.DictReader(f, delimiter="\t")
#     print(reader.fieldnames)

with open(csv_path, "r", encoding="utf-8", newline="") as f:
    reader = csv.DictReader(f, delimiter=",")  # 如果实际是逗号分隔，改成 delimiter=","

    for row in reader:
        image_name = row["image_name"].strip()
        bboxes_str = row["bboxes"].strip()

        image_path = os.path.join(image_dir, image_name)
        if not os.path.exists(image_path):
            print(f"[警告] 图片不存在，跳过: {image_path}")
            continue

        with Image.open(image_path) as img:
            img_w, img_h = img.size

        if not bboxes_str or bboxes_str == "[]":
            bboxes = []
        else:
            try:
                bboxes = ast.literal_eval(bboxes_str)
            except Exception as e:
                print(f"[警告] 解析失败，跳过 {image_name}: {e}")
                continue

        txt_name = os.path.splitext(image_name)[0] + ".txt"
        txt_path = os.path.join(output_label_dir, txt_name)

        lines = []

        for box in bboxes:
            label = str(box.get("label", "")).strip()

            if label not in class_mapping:
                print(f"[警告] 未知类别 {label}，跳过 {image_name}")
                continue

            class_id = class_mapping[label]

            try:
                xtl = float(box["xtl"])
                ytl = float(box["ytl"])
                xbr = float(box["xbr"])
                ybr = float(box["ybr"])
            except Exception as e:
                print(f"[警告] 坐标读取失败，跳过 {image_name}: {e}")
                continue

            if xbr < xtl:
                xtl, xbr = xbr, xtl
            if ybr < ytl:
                ytl, ybr = ybr, ytl

            x_center, y_center, box_w, box_h = convert_box_to_yolo(
                img_w, img_h, xtl, ytl, xbr, ybr
            )

            lines.append(
                f"{class_id} {x_center:.6f} {y_center:.6f} {box_w:.6f} {box_h:.6f}"
            )

        with open(txt_path, "w", encoding="utf-8") as out_f:
            out_f.write("\n".join(lines))

        print(f"[完成] {image_name} -> {txt_path}")

print("全部转换完成。")