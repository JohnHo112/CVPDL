import os
import re
import csv
import argparse
from ultralytics import YOLO
import torch
import cv2  # 新增：用來存可視化圖片

# 類別對應（保持與訓練一致）
# 0:car, 1:hov, 2:person, 3:motorcycle
NAMES = ["car", "hov", "person", "motorcycle"]

def ensure_dir(p):
    if not os.path.exists(p):
        os.makedirs(p)

def extract_image_id(fname):
    m = re.search(r'(\d+)', fname)
    if m:
        return int(m.group(1))
    return None

def xyxy_to_tlwh(xyxy):
    x1, y1, x2, y2 = xyxy
    left = x1
    top = y1
    w = x2 - x1
    h = y2 - y1
    return left, top, w, h

def main(args):
    weights = args.weights
    test_dir = args.test_dir
    csv_out = args.csv_out
    save_dir = args.save_dir

    ensure_dir(save_dir)

    img_paths = [os.path.join(test_dir, p) for p in sorted(os.listdir(test_dir))]
    img_paths = [p for p in img_paths if os.path.isfile(p)]
    if len(img_paths) == 0:
        raise RuntimeError("在 test_dir 找不到影像：{}".format(test_dir))

    # 載入模型
    model = YOLO(weights)

    # 推論
    results = model(
        test_dir,
        conf=args.conf,
        iou=args.iou,
        imgsz=args.imgsz,
        stream=False,
        augment=True,
    )

    # 準備 CSV 輸出
    rows = []
    indexed = []
    for i, p in enumerate(img_paths):
        fname = os.path.basename(p)
        img_id = extract_image_id(fname)
        if img_id is None:
            img_id = i + 1
        indexed.append((img_id, i, p))
    indexed.sort(key=lambda x: (x[0], x[1]))

    # 處理結果並存圖
    for img_id, idx, img_path in indexed:
        r = results[idx]
        pred_str_parts = []

        # 產生有框的圖片
        try:
            plotted = r.plot(font_size=0.1)  # numpy BGR
            vis_path = os.path.join(save_dir, os.path.basename(img_path))
            cv2.imwrite(vis_path, plotted)
        except Exception as e:
            print(f"[警告] 無法儲存 {img_path} 的結果圖：{e}")

        # 組成 PredictionString
        if r is not None and r.boxes is not None and len(r.boxes) > 0:
            xyxy = r.boxes.xyxy.cpu().numpy()
            conf = r.boxes.conf.cpu().numpy()
            cls = r.boxes.cls.cpu().numpy().astype(int)
            for j in range(xyxy.shape[0]):
                left, top, w, h = xyxy_to_tlwh(xyxy[j])
                bb_left = int(round(left))
                bb_top = int(round(top))
                bb_w = int(round(w))
                bb_h = int(round(h))
                if bb_w < 1 or bb_h < 1:
                    continue
                c = int(cls[j])
                sc = float(conf[j])
                pred_str_parts.extend([
                    f"{sc:.6f}",
                    str(bb_left),
                    str(bb_top),
                    str(bb_w),
                    str(bb_h),
                    str(c)
                ])
        # 若沒偵測到任何物件 → 塞一組 0 0 0 0 0
        if len(pred_str_parts) == 0:
            pred_str = "0 0 0 0 0"
        else:
            pred_str = " ".join(pred_str_parts)
        rows.append((img_id, pred_str))

    # 依 Image_ID 排序並輸出 CSV
    rows.sort(key=lambda x: x[0])
    out_dir = os.path.dirname(csv_out)
    if out_dir != "":
        ensure_dir(out_dir)

    with open(csv_out, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["Image_ID", "PredictionString"])
        for img_id, pred_str in rows:
            writer.writerow([img_id, pred_str])

    print("Done! CSV saved to:", csv_out)
    print("Result images saved to folder:", os.path.abspath(save_dir))

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", type=str, default="runs/detect/train/weights/best.pt")
    parser.add_argument("--test_dir", type=str, default="dataset_yolo/images/test")
    parser.add_argument("--csv_out", type=str, default="./submission.csv")
    parser.add_argument("--save_dir", type=str, default="./pred_vis")
    parser.add_argument("--device", type=str, default="0")

    parser.add_argument("--imgsz", type=int, default=1600)
    parser.add_argument("--conf", type=float, default=0.05)
    parser.add_argument("--iou", type=float, default=0.7)

    args = parser.parse_args()
    main(args)
