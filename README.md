# 🚗 Car Segmentation with SAM 2

Extract cars from images with transparent backgrounds using Meta's Segment Anything Model 2 (SAM 2) and YOLOv8.

## ✨ Features

- 🚗 **Automatic car detection** using YOLOv8
- 🎯 **Precise segmentation** with SAM 2 (improved accuracy)
- 🖼️ **Background removal** with transparent output
- ⚡ **Batch processing** support
- 🎨 **Multiple background options** (transparent, white, black, custom)
- 🔧 **Edge refinement** for better quality
- 🚀 **Faster inference** with SAM 2's optimized architecture

## 📦 Installation

```bash
# Clone the repository
git clone https://github.com/yourusername/car-segmentation-sam.git
cd car-segmentation-sam

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

## 🚀 Quick Start

### Download SAM 2 Model

```python
from src import download_sam2_checkpoint

# Download SAM 2 checkpoint (large is the most accurate)
checkpoint_path, config = download_sam2_checkpoint("large", save_dir="models")
```

### Process Single Image

```python
from src import CarSegmentor

# Initialize
segmentor = CarSegmentor(
    sam_checkpoint="models/sam2_hiera_large.pt",
    sam_config="sam2_hiera_l.yaml"
)

# Process image
result = segmentor.process_image(
    "data/input/car.jpg",
    "data/output/car_no_bg.png",
    background="transparent"
)
```

### Command Line Usage

```bash
# Single image
python examples/demo.py --input data/input/car.jpg --output data/output/result.png

# Batch processing
python examples/demo.py --input data/input/ --output data/output/ --batch

# Different background
python examples/demo.py --input car.jpg --output result.png --background white

# Use smaller model (faster but less accurate)
python examples/demo.py --input car.jpg --output result.png --sam-model tiny
```

## 📖 Usage Examples

### Basic Usage

```python
from src import CarSegmentor

segmentor = CarSegmentor(
    sam_checkpoint="models/sam2_hiera_large.pt",
    sam_config="sam2_hiera_l.yaml"
)

# Transparent background
result = segmentor.process_image("car.jpg", "output.png")

# White background
result = segmentor.process_image("car.jpg", "output.png", background="white")

# Custom background color (RGB)
result = segmentor.process_image("car.jpg", "output.png", background=(200, 200, 255))
```

### Batch Processing

```python
# Process all images in directory
segmentor.process_directory(
    input_dir="data/input",
    output_dir="data/output",
    background="transparent",
    feather=2
)
```

### Advanced Options

```python
# Process with edge feathering
result = segmentor.process_image(
    "car.jpg",
    "output.png",
    feather=5  # Larger value = softer edges
)

# Keep cars separate (don't combine masks)
result = segmentor.process_image(
    "car.jpg",
    "output.png",
    combine_cars=False
)
```

## 🏗️ Project Structure

```
car-segmentation-sam/
├── README.md
├── requirements.txt
├── .gitignore
├── models/                  # SAM 2 checkpoints (download here)
│   └── sam2_hiera_large.pt
├── data/
│   ├── input/              # Input images
│   └── output/             # Output images
├── src/
│   ├── __init__.py
│   ├── segment.py          # Main segmentation logic (SAM 2)
│   ├── car_detector.py     # YOLO car detection
│   ├── background_remover.py  # Background removal
│   └── utils.py            # Helper functions
├── examples/
│   └── demo.py             # Demo script
└── notebooks/
    └── tutorial.ipynb      # Tutorial notebook
```

## 🤖 SAM 2 Model Options

| Model     | Size    | Speed   | Accuracy | Config File        |
| --------- | ------- | ------- | -------- | ------------------ |
| large     | ~224 MB | Medium  | Best     | sam2_hiera_l.yaml  |
| base_plus | ~80 MB  | Fast    | Great    | sam2_hiera_b+.yaml |
| small     | ~44 MB  | Faster  | Good     | sam2_hiera_s.yaml  |
| tiny      | ~39 MB  | Fastest | Decent   | sam2_hiera_t.yaml  |

Download links:

- **large**: https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt
- **base_plus**: https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt
- **small**: https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt
- **tiny**: https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt

## 🔧 Troubleshooting

### CUDA Out of Me2 model:

```python
segmentor = CarSegmentor(
    sam_checkpoint="models/sam2_hiera_tiny.pt",
    sam_config="sam2_hiera_t.yaml"  # Smallest
    sam_checkpoint="models/sam_vit_b_01ec64.pth",
    sam_model_type="vit_b"  # Smaller model
)
```

### No Cars Detected

Adjust YOLO confidence threshold:

```python
from src import CarDetector

detector = CarDetector(confidence=0.3)  # Lower threshold
```

### Poor Mask Quality

Try edge refinement and feathering:

```python
result = segmentor.process_image(
    "car.jpg",
    "output.png",
    feather=5  # Increase for softer edges
)
```

## 📄 License

MIT License

## 🙏 Acknowledgments2 (SAM 2)](https://github.com/facebookresearch/segment-anything-2) by Meta AI

- [YOLOv8](https://github.com/ultralytics/ultralytics) by Ultralytics

## 🆕 What's New in SAM 2

- **Improved accuracy** on object boundaries
- **Faster inference** with optimized Hiera backbone
- **Better handling** of complex scenes
- **Smaller model sizes** compared to SAM 1
- **Enhanced temporal consistency** for video (future feature)
- [Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything) by Meta AI
- [YOLOv8](https://github.com/ultralytics/ultralytics) by Ultralytics
