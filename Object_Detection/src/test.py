from ultralytics import YOLO
from ensemble_boxes import weighted_boxes_fusion
import torch
import argparse
from utils import *

def test(args):
    test_data_dir = args.test_data_dir
    model_checkpoint = args.model_checkpoint

    # Load model
    model = YOLO(model_checkpoint)

    # Run inference
    results = model(
        test_data_dir,
        conf=0.1, 
        iou=1, 
        stream=False
    )

    preds = []

    # Iterate each image result
    for result in results:
        image_id = int(result.path.split("/")[-1][:-4])

        # yolo prediction results
        boxes = result.boxes.xyxy.cpu().numpy()  # xyxy 格式
        scores = result.boxes.conf.cpu().numpy()
        labels = result.boxes.cls.cpu().numpy() if result.boxes.cls is not None else [0] * len(scores)

        if len(boxes) == 0:
            preds.append({
                "boxes": torch.zeros((0, 4)),
                "labels": torch.zeros(0),
                "image_id": image_id,
                "confs": torch.zeros(0)
            })
            continue

        # convert to normalized xywh for wbf
        h, w = result.orig_shape
        boxes_norm = []
        for box in boxes:
            x1, y1, x2, y2 = box
            boxes_norm.append([
                x1 / w, y1 / h, x2 / w, y2 / h
            ])
        boxes_norm = [boxes_norm]
        scores_list = [scores.tolist()]
        labels_list = [labels.tolist()]

        # wbf
        boxes_wbf, scores_wbf, labels_wbf = weighted_boxes_fusion(
            boxes_norm,
            scores_list,
            labels_list,
            weights=None,
            iou_thr=0.7,
            skip_box_thr=0.2
        )

        # convert to original coordinate
        boxes_final = []
        for b in boxes_wbf:
            x1, y1, x2, y2 = b
            boxes_final.append([x1 * w, y1 * h, x2 * w, y2 * h])
        boxes_final = torch.tensor(boxes_final, dtype=torch.float32)
        confs_final = torch.tensor(scores_wbf, dtype=torch.float32)
        labels_final = torch.tensor(labels_wbf, dtype=torch.int64)

        # save submission format
        preds.append({
            "boxes": boxes_final,
            "labels": labels_final,
            "image_id": image_id,
            "confs": confs_final
        })

    save_submission(preds, filename="submission.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--test_data_dir', type=str, default='test/img')
    parser.add_argument('--model_checkpoint', type=str, default='runs/final/weights/best.pt')
    args = parser.parse_args()
    test(args)
