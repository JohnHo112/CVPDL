# HW2: Long-Tailed Object Detection

## Environment
- **OS:** Ubuntu 22.04  
- **CUDA:** 12.2  
- **GPU:** RTX 2080 Ti  
- **Python:** 3.10

## Environment Setup
Create and activate the conda environment:
```bash
conda create --name cvpdl_hw2 python=3.10
conda activate cvpdl_hw2
```

Install all dependencies:
```bash
pip install -r requirements.txt
```

## Dataset
Download and unzip the provided dataset `ntu-cvpdl-2025-hw-2.zip` into the project root directory:
```bash
unzip ntu-cvpdl-2025-hw-2.zip
```

## Preprocessing
Since this project uses **Ultralytics YOLOv11**, the dataset must be converted into YOLO format before training.

Run preprocessing:
```bash
python src/preprocessing.py --root CVPDL_hw2/CVPDL_hw2 --out dataset_yolo
```

* `root`: The dataset directory.
* `out`: The output of YOLO-formatted training dataset.

After running, you will see the following files generated:
```
dataset_yolo/
data.yaml
```

## Directory Structure
```bash
root
│-- CVPDL_hw2/            # Unzip the dataset from TA
│-- dataset_yolo/         # YOLO-formatted training dataset
│-- src/                  # Source code
│-- .gitignore
│-- data.yaml             # Dataset configuration for YOLO
│-- ntu-cvpdl-2025-hw-2.zip
│-- readme.md
│-- requirements.txt
│-- sample_submission.csv
```

## Training
Run the following command to start training:
```bash
python src/train.py
```

After training, a directory named `runs/` will be created in the root, containing model weights and training logs.

## Inference
Run the following command for inference:
```bash
python src/test.py --weights "runs/detect/train/weights/best.pt" --test_dir "dataset_yolo/images/test"
```

* `weights`: The model checkpoint.
* `test_dir`: The test image directory.

The final prediction file will be saved as submission.csv in the project root directory.

## Oversampling
Run the following command to do the oversampling
```bash
python src/oversample.py --src "dataset_yolo" --out "dataset_yolo_oversampled"
```

* `src`: Original YOLO dataset root. Expect images/train and labels/train under it.
* `out`: Output root for oversampled dataset.

After running, you will see the following files generated:
```
dataset_yolo_oversampled/
data.yaml
```