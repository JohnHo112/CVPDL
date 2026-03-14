# HW3: Image Generation

## Environment
- **OS:** Ubuntu 24.04  
- **CUDA:** 13.0
- **GPU:** RTX 5090
- **Python:** 3.10

## Environment Setup
Create and activate the conda environment:
```bash
conda create --name cvpdl_hw3 python=3.10
conda activate cvpdl_hw3
```

Install all dependencies:
```bash
pip install -r requirements.txt
```

## Dataset
Download and unzip the provided dataset `mnist.zip` into the project root directory:
```bash
unzip mnist.zip -d mnist
```

## Directory Structure
```bash
root/
│-- mnist/                        # Unzipped dataset from TA
│-- src/                          # Source code
│   ├── dataloader.py             # Dataloader implementation code
│   ├── forward_process.py        # Forward diffusion process code
│   ├── get_parameter_number.py   # Count model parameters code
│   ├── model.py                  # UNet model code
│   ├── test.py                   # Inference and generate results code
│   └── train.py                  # Training code
│-- .gitignore
│-- mnist.zip
│-- readme.md
│-- requirements.txt
```

## Training
Run the following command to start training:
```bash
python src/train.py
```

After training:
* `runs/`: TensorBoard logs (loss visualization)
* `model.pth`: Saved model weights

You can visualize training progress with TensorBoard:
```bash
tensorboard --logdir=runs
```

## Testing
Run the following command to start testing and image generation:
```bash
python src/test.py
```
Output files:
* `diffusion_process.png`: Visualization of the denoising process
* `generated_image/`: Folder containing 10,000 generated images 
(`00001.png` – `10000.png`)

## FID evaluation
run the following command to evalution the FID score:
```bash
python -m pytorch_fid generated_image mnist
```

