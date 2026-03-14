from ultralytics import YOLO
import torch
import argparse

def main(args):
    model_yaml = args.model_yaml
    dataset_yaml = args.dataset_yaml

    model = YOLO(model_yaml)  # 注意：是 .yaml，不是 .pt
    model.train(
        data=dataset_yaml, 
        epochs=200, 
        imgsz=1600,
        batch=4,
        pretrained=False
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_yaml', type=str, default='yolo11s.yaml')
    parser.add_argument('--dataset_yaml', type=str, default='data.yaml')
    args = parser.parse_args()
    main(args)