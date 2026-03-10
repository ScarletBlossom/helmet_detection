import argparse
import random
import shutil
from pathlib import Path


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in IMAGE_EXTS


def collect_pairs(images_dir: Path, labels_dir: Path):
    """
    收集图片-标签配对。
    只有同时存在同名图片和 .txt 标签的样本才会被纳入划分。
    """
    image_files = [p for p in images_dir.iterdir() if p.is_file() and is_image_file(p)]
    pairs = []
    missing_labels = []
    missing_images = []

    label_map = {p.stem: p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"}
    image_map = {p.stem: p for p in image_files}

    for stem, img_path in image_map.items():
        label_path = label_map.get(stem)
        if label_path is not None:
            pairs.append((img_path, label_path))
        else:
            missing_labels.append(img_path.name)

    for stem, label_path in label_map.items():
        if stem not in image_map:
            missing_images.append(label_path.name)

    return pairs, missing_labels, missing_images


def ensure_dirs(root: Path):
    train_img_dir = root / "images" / "train"
    val_img_dir = root / "images" / "val"
    train_label_dir = root / "labels" / "train"
    val_label_dir = root / "labels" / "val"

    train_img_dir.mkdir(parents=True, exist_ok=True)
    val_img_dir.mkdir(parents=True, exist_ok=True)
    train_label_dir.mkdir(parents=True, exist_ok=True)
    val_label_dir.mkdir(parents=True, exist_ok=True)

    return train_img_dir, val_img_dir, train_label_dir, val_label_dir


def move_or_copy_file(src: Path, dst: Path, copy: bool):
    if copy:
        shutil.copy2(src, dst)
    else:
        shutil.move(str(src), str(dst))


def split_dataset(
    dataset_root: Path,
    train_ratio: float = 0.8,
    seed: int = 42,
    copy: bool = False,
):
    images_dir = dataset_root / "images"
    labels_dir = dataset_root / "labels"

    if not images_dir.exists():
        raise FileNotFoundError(f"图片目录不存在: {images_dir}")
    if not labels_dir.exists():
        raise FileNotFoundError(f"标签目录不存在: {labels_dir}")

    # 防止已经划分过的目录被再次当作原始数据扫描
    raw_images = [p for p in images_dir.iterdir() if p.is_file() and is_image_file(p)]
    raw_labels = [p for p in labels_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt"]

    if not raw_images:
        raise RuntimeError(
            f"{images_dir} 下没有发现原始图片文件。\n"
            f"请确认你的原始图片是直接放在 images/ 下，而不是已经在 images/train 或 images/val 里。"
        )
    if not raw_labels:
        raise RuntimeError(
            f"{labels_dir} 下没有发现原始标签文件。\n"
            f"请确认你的原始标签是直接放在 labels/ 下，而不是已经在 labels/train 或 labels/val 里。"
        )

    pairs, missing_labels, missing_images = collect_pairs(images_dir, labels_dir)

    if not pairs:
        raise RuntimeError("没有找到任何同名的图片-标签配对，请检查文件名是否一致。")

    random.seed(seed)
    random.shuffle(pairs)

    train_count = int(len(pairs) * train_ratio)
    if train_count <= 0:
        train_count = 1
    if train_count >= len(pairs):
        train_count = len(pairs) - 1

    train_pairs = pairs[:train_count]
    val_pairs = pairs[train_count:]

    train_img_dir, val_img_dir, train_label_dir, val_label_dir = ensure_dirs(dataset_root)

    for img_path, label_path in train_pairs:
        move_or_copy_file(img_path, train_img_dir / img_path.name, copy)
        move_or_copy_file(label_path, train_label_dir / label_path.name, copy)

    for img_path, label_path in val_pairs:
        move_or_copy_file(img_path, val_img_dir / img_path.name, copy)
        move_or_copy_file(label_path, val_label_dir / label_path.name, copy)

    print("=" * 60)
    print(f"数据集根目录: {dataset_root}")
    print(f"总配对样本数: {len(pairs)}")
    print(f"训练集数量: {len(train_pairs)}")
    print(f"验证集数量: {len(val_pairs)}")
    print(f"模式: {'复制' if copy else '移动'}")
    print("-" * 60)

    if missing_labels:
        print(f"有 {len(missing_labels)} 张图片没有对应标签，已跳过：")
        for name in missing_labels[:10]:
            print(f"  [缺少标签] {name}")
        if len(missing_labels) > 10:
            print(f"  ... 其余 {len(missing_labels) - 10} 个未显示")

    if missing_images:
        print(f"有 {len(missing_images)} 个标签没有对应图片，已跳过：")
        for name in missing_images[:10]:
            print(f"  [缺少图片] {name}")
        if len(missing_images) > 10:
            print(f"  ... 其余 {len(missing_images) - 10} 个未显示")

    print("-" * 60)
    print("划分完成，目录结构如下：")
    print(dataset_root / "images" / "train")
    print(dataset_root / "images" / "val")
    print(dataset_root / "labels" / "train")
    print(dataset_root / "labels" / "val")
    print("=" * 60)


def main():
    parser = argparse.ArgumentParser(description="自动划分 YOLO 数据集 train/val")
    parser.add_argument(
        "--root",
        type=str,
        required=True,
        help="数据集根目录，例如 D:/your_dataset/helmet",
    )
    parser.add_argument(
        "--train-ratio",
        type=float,
        default=0.8,
        help="训练集比例，默认 0.8",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="随机种子，默认 42",
    )
    parser.add_argument(
        "--copy",
        action="store_true",
        help="使用复制模式，不移动原文件；默认是移动",
    )

    args = parser.parse_args()

    dataset_root = Path(args.root)
    split_dataset(
        dataset_root=dataset_root,
        train_ratio=args.train_ratio,
        seed=args.seed,
        copy=args.copy,
    )


if __name__ == "__main__":
    main()