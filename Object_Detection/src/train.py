from ultralytics import YOLO
import torch
import argparse

def train(args):
    pretrain_weight = args.pretrain_weight
    dataset_yaml = args.dataset_yaml
    model_yaml = args.model_yaml

    # load yolo11m classication backbone pre-trained on imagenet
    cls_model = torch.load(pretrain_weight, weights_only=False)["model"]
    # print(cls_model.model[:9])
    cls_backbone_state = cls_model.model[:9].state_dict()

    det_model = YOLO(model_yaml)
    # print(det_model.model.model[:9])
    det_backbone = det_model.model.model[:9]
    det_backbone.load_state_dict(cls_backbone_state, strict=False,)

    # freeze backbone
    for p in det_model.model.model[:9].parameters():
        p.requires_grad = False

    det_model.train(
        data=dataset_yaml, 
        epochs=20,
        pretrained=False,
        project="runs",
        name="stage1",
        )  

    # freeze backbone
    for p in det_model.model.model[7:9].parameters():
        p.requires_grad = True

    det_model.train(
        data=dataset_yaml, 
        epochs=10,
        pretrained=False,
        resume=True,
        project="runs",
        name="stage2",
        )  

    # freeze backbone
    for p in det_model.model.model[5:7].parameters():
        p.requires_grad = True

    det_model.train(
        data=dataset_yaml, 
        epochs=10,
        pretrained=False,
        resume=True,
        project="runs",
        name="stage3",
        ) 

    # unfreeze backbone
    for p in det_model.model.model[:5].parameters():
        p.requires_grad = True

    det_model.train(
        data=dataset_yaml, 
        epochs=60,
        resume=True, 
        pretrained=False,
        lr0=1e-3,
        project="runs",
        name="final",
        )

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--pretrain_weight', type=str, default='src/yolo11m-cls.pt')
    parser.add_argument('--model_yaml', type=str, default='yolo11m.yaml')
    parser.add_argument('--dataset_yaml', type=str, default='dataset.yaml')
    args = parser.parse_args()
    train(args)