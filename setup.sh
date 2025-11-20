#!/bin/bash
set -e

echo "Starting setup..."

# 1. Install PyTorch with CUDA support
# Using CUDA 12.4 as per FlashVSR original requirements
echo "Installing PyTorch..."
pip install torch==2.6.0 torchvision==0.21.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cu124

# 2. Clone FlashVSR if not present
if [ ! -d "FlashVSR" ]; then
    echo "Cloning FlashVSR..."
    git clone https://github.com/OpenImagingLab/FlashVSR.git
else
    echo "FlashVSR directory already exists."
fi

# 3. Install other dependencies
echo "Installing dependencies..."
pip install -r requirements.txt

# 4. Install FlashVSR in editable mode
echo "Installing FlashVSR package..."
cd FlashVSR
pip install -e .
cd ..

# 5. Install Block-Sparse-Attention
# This is a critical dependency as per FlashVSR instructions
if python -c "import torch; print(torch.cuda.is_available())" | grep -q "True"; then
    echo "CUDA is available. Installing Block-Sparse-Attention..."
    if [ ! -d "Block-Sparse-Attention" ]; then
        git clone https://github.com/mit-han-lab/Block-Sparse-Attention
    fi
    cd Block-Sparse-Attention
    # Ensure build deps are met
    pip install packaging ninja
    python setup.py install
    cd ..
else
    echo "CUDA not found. Skipping Block-Sparse-Attention compilation. This may cause runtime errors if running on CPU (which is not supported by FlashVSR)."
fi

# 6. Download Weights
echo "Downloading Model Weights..."
if [ ! -d "FlashVSR-v1.1" ]; then
    # Check if git-lfs is installed
    if ! command -v git-lfs &> /dev/null; then
        echo "git-lfs could not be found. Attempting to install..."
        # Attempt install (this might fail if no sudo, but worth a try or warning)
        if command -v apt-get &> /dev/null; then
            sudo apt-get update && sudo apt-get install -y git-lfs
        else
             echo "Please install git-lfs manually to download weights."
        fi
    fi
    git lfs install
    git clone https://huggingface.co/JunhaoZhuang/FlashVSR-v1.1
else
    echo "FlashVSR-v1.1 weights directory already exists."
fi

echo "Setup complete!"
echo "You can now run the restoration pipeline using: python restore.py --input <video_or_folder> --output <output_folder>"
