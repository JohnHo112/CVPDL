import csv
import torch

def save_submission(targets, filename="src/results/submission.csv"):
    with open(filename, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["Image_ID", "PredictionString"])  # header

        for t in targets:
            boxes = t["boxes"]
            labels = t["labels"]
            image_id = t["image_id"]
            confs = t["confs"]

            # convert to int (tensor/list/int are ok)
            if isinstance(image_id, torch.Tensor):
                if image_id.numel() == 1:
                    image_id = int(image_id.item())
                else:
                    image_id = int(image_id[0].item())
            elif isinstance(image_id, list):
                image_id = int(image_id[0])
            else:
                image_id = int(image_id)

            # convert to list
            boxes = boxes.cpu().tolist() if isinstance(boxes, torch.Tensor) else boxes
            labels = labels.cpu().tolist() if isinstance(labels, torch.Tensor) else labels

            pred_list = []
            for conf, box, label in zip(confs, boxes, labels):
                pred_list.append(
                    f"{conf} {int(box[0])} {int(box[1])} {int(box[2])-int(box[0])} {int(box[3])-int(box[1])} {0}"
                )

            prediction_string = " ".join(pred_list)
            writer.writerow([image_id, prediction_string])

def xywh_to_yolo(img_w, img_h, left, top, width, height):
    cx = (left + width / 2) / img_w
    cy = (top + height / 2) / img_h
    w = width / img_w
    h = height / img_h
    return cx, cy, w, h