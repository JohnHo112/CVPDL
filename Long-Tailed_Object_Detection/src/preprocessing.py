import os
import glob
import random
import shutil
from PIL import Image
import argparse

# 四類別固定映射（你給的）：0:car, 1:hov, 2:person, 3:motorcycle
NAMES = ["car", "hov", "person", "motorcycle"]
VALID_CLASSES = set(range(len(NAMES)))

def makedirs(p):
    if not os.path.exists(p):
        os.makedirs(p)

def read_size(img_path):
    with Image.open(img_path) as im:
        return im.width, im.height

def convert_line_to_yolo(line, W, H):
    # 支援 "1, 34, 50, 20, 10" 或 "1,34,50,20,10" 等寫法
    parts = [t.strip() for t in line.strip().split(",")]
    if len(parts) != 5:
        return None  # 格式錯誤
    try:
        c = int(float(parts[0]))
        x_tl = float(parts[1])
        y_tl = float(parts[2])
        w = float(parts[3])
        h = float(parts[4])
    except Exception:
        return None

    if c not in VALID_CLASSES or W <= 0 or H <= 0 or w <= 0 or h <= 0:
        return None

    # 轉中心座標（像素）
    cx = x_tl + w / 2.0
    cy = y_tl + h / 2.0

    # 轉相對比例並裁到 [0,1]
    x_rel = max(0.0, min(1.0, cx / W))
    y_rel = max(0.0, min(1.0, cy / H))
    w_rel = max(0.0, min(1.0, w / W))
    h_rel = max(0.0, min(1.0, h / H))

    # 忽略極小或無效框（你可視需求調整閾值）
    if w_rel <= 0 or h_rel <= 0:
        return None

    return f"{c} {x_rel:.6f} {y_rel:.6f} {w_rel:.6f} {h_rel:.6f}"

def write_yolo_label(src_img, src_txt, dst_txt):
    W, H = read_size(src_img)
    lines_out = []
    if os.path.exists(src_txt):
        with open(src_txt, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip() == "":
                    continue
                yline = convert_line_to_yolo(line, W, H)
                if yline is not None:
                    lines_out.append(yline)

    # 即使沒有標註，也寫出「空檔案」，讓 YOLO 將其視為負樣本
    with open(dst_txt, "w", encoding="utf-8") as f:
        if lines_out:
            f.write("\n".join(lines_out))

def gather_train_pairs(train_dir):
    # 找到所有影像；對應標註檔案以同名 .txt
    img_paths = sorted(glob.glob(os.path.join(train_dir, "*.png")))
    pairs = []
    for img in img_paths:
        base = os.path.splitext(os.path.basename(img))[0]
        txt = os.path.join(train_dir, base + ".txt")
        pairs.append((img, txt))
    return pairs

def copy_and_convert(pairs, images_out_dir, labels_out_dir):
    makedirs(images_out_dir)
    makedirs(labels_out_dir)
    for img, txt in pairs:
        base = os.path.splitext(os.path.basename(img))[0]
        dst_img = os.path.join(images_out_dir, base + ".png")
        dst_txt = os.path.join(labels_out_dir, base + ".txt")
        shutil.copy2(img, dst_img)
        write_yolo_label(dst_img, txt, dst_txt)

def copy_test_images(test_dir, images_test_out_dir):
    makedirs(images_test_out_dir)
    test_imgs = sorted(glob.glob(os.path.join(test_dir, "*.png")))
    for img in test_imgs:
        shutil.copy2(img, os.path.join(images_test_out_dir, os.path.basename(img)))

def write_yaml(yaml_path, train_img_dir, val_img_dir, test_img_dir=None):
    with open(yaml_path, "w", encoding="utf-8") as f:
        f.write("nc: 4\n")
        f.write("names: [car, hov, person, motorcycle]\n")
        f.write(f"train: {train_img_dir}\n")
        f.write(f"val: {val_img_dir}\n")
        if test_img_dir is not None:
            f.write(f"test: {test_img_dir}\n")

def main(args):
    root = args.root
    out = args.out
    val_ratio = args.val_ratio
    seed = args.seed

    random.seed(seed)

    train_dir = os.path.join(root, "train")
    test_dir = os.path.join(root, "test")

    # 目標結構
    images_train = os.path.join(out, "images", "train")
    images_val   = os.path.join(out, "images", "val")
    images_test  = os.path.join(out, "images", "test")
    labels_train = os.path.join(out, "labels", "train")
    labels_val   = os.path.join(out, "labels", "val")

    # 蒐集 /train 影像-標註配對
    pairs = gather_train_pairs(train_dir)
    if len(pairs) == 0:
        raise RuntimeError("在 /train 底下找不到任何 .png 影像。")

    # 切分
    random.shuffle(pairs)
    n_total = len(pairs)
    n_val = int(n_total * val_ratio)
    val_pairs = pairs[:n_val]
    train_pairs = pairs[n_val:]

    # 轉檔
    copy_and_convert(train_pairs, images_train, labels_train)
    copy_and_convert(val_pairs, images_val, labels_val)

    # test 只有影像
    if os.path.exists(test_dir):
        copy_test_images(test_dir, images_test)
        test_for_yaml = images_test
    else:
        test_for_yaml = None

    # data.yaml
    yaml_path = "data.yaml"
    # 用絕對路徑可避免工作目錄不同造成的問題
    write_yaml(
        yaml_path,
        images_train,
        images_val,
        test_for_yaml if test_for_yaml else None
    )

    print("Done!")
    print("YOLO 資料集已建立於：", out)
    print("data.yaml：", yaml_path)
    print("類別順序：", NAMES)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="CVPDL_hw2/CVPDL_hw2")
    parser.add_argument("--out", type=str, default="dataset_yolo")
    parser.add_argument("--val_ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=1234)
    args = parser.parse_args()
    main(args)
