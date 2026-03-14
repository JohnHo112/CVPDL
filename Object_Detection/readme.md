# HW1: Object Detection

## Environment
- **OS:** Ubuntu 22.04  
- **CUDA:** 12.2  
- **GPU:** RTX 2080 Ti  
- **Python:** 3.10.18  

## Environment Setup
Create and activate the conda environment:
```bash
conda create --name cvpdl python=3.10.18
conda activate cvpdl
```

Install all dependencies:
```bash
pip install -r requirements.txt
```

## Dataset
Download and unzip the provided dataset `ntu-cvpdl-2025-hw-1.zip` into the project root directory:
```bash
unzip ntu-cvpdl-2025-hw-1.zip
```

## Preprocessing
Since this project uses **Ultralytics** **YOLOv11**,
the dataset must be converted into YOLO format before training.

Run preprocessing:
```bash
python src/preprocessing.py --IMG_DIR "train/img" --GT_FILE "train/gt.txt" --OUT_DIR "yolo_dataset"
```

After running, you will see the following files generated:
```bash
yolo_dataset/
dataset.yaml
```

## Directory Structure
```bash
root
│-- src/                  # Source code
│-- test/                 # Testing dataset
│-- train/                # Training dataset
│-- yolo_dataset/         # YOLO-formatted training dataset
│-- .gitignore
│-- dataset.yaml          # Dataset configuration for YOLO
│-- ntu-cvpdl-2025-hw-1.zip
│-- README.md
│-- requirements.txt
│-- sample_submission.csv
```

## Training
This model uses a pre-trained classification backbone from **Ultralytics**:

|Model|link|
|---|---|
|`yolo11m-cls.pt` |[link](https://github.com/ultralytics/assets/releases/download/v8.3.0/yolo11m-cls.pt)|

Please download it and place it inside the `src/` folder.

Run the following command to start training:
```bash
python src/train.py --pretrain_weight "src/yolo11m-cls.pt" --model_yaml "yolo11m.yaml" --dataset_yaml "dataset.yaml"
```
After training, a directory named `runs/` will be created in the root,
containing model weights and training logs.

## Inference
Run the following command for inference:
```bash
python src/test.py --test_data_dir "test/img" --model_checkpoint "runs/final/weights/best.pt"
```

The final prediction file will be saved as `submission.csv` in the project root directory.