# FlashVSR Video Restoration Pipeline

This repository provides a pipeline for restoring and enhancing video footage using [FlashVSR](https://github.com/OpenImagingLab/FlashVSR). It is specifically tailored for enhancing 2K h264 footage that may be blurry or out of focus (e.g., conveyor belt streams).

## Features

*   **Video Restoration**: Uses FlashVSR v1.1 to upscale and enhance videos (4x upscale by default).
*   **Deblurring Focus**: Tuned defaults (`local_range=9`) to favor sharpness for blurry inputs.
*   **Batch Processing**: Supports processing a single video file or an entire folder of videos.

## Prerequisites

*   NVIDIA GPU with CUDA support (A100/A800/H200 recommended by FlashVSR, but works on others with `Block-Sparse-Attention` support).
*   Python 3.11
*   [FlashVSR](https://github.com/OpenImagingLab/FlashVSR) repository.

## Installation

1.  **Clone this repository**:
    ```bash
    git clone <this-repo-url>
    cd <this-repo-name>
    ```

2.  **Run the setup script**:
    This script will clone the official FlashVSR repository, install dependencies, and download the necessary model weights.
    ```bash
    bash setup.sh
    ```

    *Note: This process involves compiling `Block-Sparse-Attention` which may take some time and memory.*

## Usage

### Single Video

To process a single video file:

```bash
python restore.py --input path/to/video.mp4 --output path/to/output_folder
```

### Batch Processing

To process a folder of videos:

```bash
python restore.py --input path/to/video_folder --output path/to/output_folder
```

### Advanced Options

*   `--model_path`: Path to the FlashVSR v1.1 weights (default: `./FlashVSR-v1.1`).
*   `--sparse_ratio`: Controls the sparsity of the attention mechanism (default: `2.0` for stability. Use `1.5` for speed).
*   `--local_range`: Controls local attention range (default: `9` for sharper details, `11` for more stability).
*   `--seed`: Random seed (default: `0`).

## Troubleshooting

*   **Import Errors**: If you see errors about `diffsynth` or `utils`, make sure you have run `setup.sh` and that the `FlashVSR` directory is present. The `restore.py` script expects to be able to import these modules. The setup script installs `FlashVSR` in editable mode.
*   **CUDA/Memory Errors**: FlashVSR is memory intensive. Try closing other applications or using a smaller video resolution if possible (though the pipeline expects 2K).
