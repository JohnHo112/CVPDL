import os
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split
import argparse
from tqdm import tqdm

from utils import xywh_to_yolo

def preprocessing(args):
    # === config ===
    IMG_DIR = args.IMG_DIR      
    GT_FILE = args.GT_FILE     
    OUT_DIR = args.OUT_DIR   
    VAL_SPLIT = args.VAL_SPLIT         
    CLASS_ID = args.CLASS_ID            

    # make yolo dataset directory
    os.makedirs(f"{OUT_DIR}/images/train", exist_ok=True)
    os.makedirs(f"{OUT_DIR}/images/val", exist_ok=True)
    os.makedirs(f"{OUT_DIR}/labels/train", exist_ok=True)
    os.makedirs(f"{OUT_DIR}/labels/val", exist_ok=True)

    # read ground truth file
    df = pd.read_csv(GT_FILE, header=None)
    df.columns = ["id", "left", "top", "width", "height"]

    # group the image by its id
    img_ids = df["id"].unique()
    train_ids, val_ids = train_test_split(img_ids, test_size=VAL_SPLIT, random_state=42)
    print("---Preprocessing to yolo format---")

    for img_id in tqdm(img_ids):
        img_path = os.path.join(IMG_DIR, f"{img_id:08d}.jpg")
        if not os.path.exists(img_path):
            continue

        img = Image.open(img_path)
        img_w, img_h = img.size

        records = df[df["id"] == img_id]
        yolo_lines = []
        for _, row in records.iterrows():
            cx, cy, w, h = xywh_to_yolo(img_w, img_h, row["left"], row["top"], row["width"], row["height"])
            yolo_lines.append(f"{CLASS_ID} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

        # check the id in train or val
        if img_id in train_ids:
            split = "train"
        else:
            split = "val"

        # save images
        img.save(f"{OUT_DIR}/images/{split}/{img_id}.jpg")

        # write label file
        with open(f"{OUT_DIR}/labels/{split}/{img_id}.txt", "w") as f:
            f.write("\n".join(yolo_lines))

    # create dataset.yaml
    with open(f"dataset.yaml", "w") as f:
        f.write(
        f"train: \n- {OUT_DIR}/images/train \n- {OUT_DIR}/images/val \nval: {OUT_DIR}/images/val \nnc: 1 \nnames: ['pig']")
    
if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--IMG_DIR', type=str, default='train/img')
    parser.add_argument('--GT_FILE', type=str, default='train/gt.txt')
    parser.add_argument('--OUT_DIR', type=str, default='yolo_dataset')
    parser.add_argument('--VAL_SPLIT', type=float, default=0.2)
    parser.add_argument('--CLASS_ID', type=int, default=0)
    args = parser.parse_args()
    preprocessing(args)
