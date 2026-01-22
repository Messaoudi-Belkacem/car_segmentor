# 🚗 Car Segmentation with SAM

Extract cars from images with transparent backgrounds using Meta's Segment Anything Model (SAM) and YOLOv8.

## ✨ Features

- 🚗 **Automatic car detection** using YOLOv8
- 🎯 **Precise segmentation** with SAM
- 🖼️ **Background removal** with transparent output
- ⚡ **Batch processing** support
- 🎨 **Multiple background options** (transparent, white, black, custom)
- 🔧 **Edge refinement** for better quality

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

### Download SAM Model

```python
from src import download_sam_checkpoint

# Download SAM checkpoint (vit_h is the largest and most accurate)
checkpoint_path = download_sam_checkpoint("vit_h", save_dir="models")
```

### Process Single Image

```python
from src import CarSegmentor

# Initialize
segmentor = CarSegmentor(
    sam_checkpoint="models/sam_vit_h_4b8939.pth",
    sam_model_type="vit_h"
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
python examples/demo.py --input car.jpg --output result.png --sam-model vit_b
```

## 📖 Usage Examples

### Basic Usage

```python
from src import CarSegmentor

segmentor = CarSegmentor(
    sam_checkpoint="models/sam_vit_h_4b8939.pth",
    sam_model_type="vit_h"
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
├── models/                  # SAM checkpoints (download here)
│   └── sam_vit_h_4b8939.pth
├── data/
│   ├── input/              # Input images
│   └── output/             # Output images
├── src/
│   ├── __init__.py
│   ├── segment.py          # Main segmentation logic
│   ├── car_detector.py     # YOLO car detection
│   ├── background_remover.py  # Background removal
│   └── utils.py            # Helper functions
├── examples/
│   └── demo.py             # Demo script
└── notebooks/
    └── tutorial.ipynb      # Tutorial notebook
```

## 🤖 SAM Model Options

| Model | Size | Speed | Accuracy |
|-------|------|-------|----------|
| vit_h | 2.4 GB | Slow | Best |
| vit_l | 1.2 GB | Medium | Good |
| vit_b | 375 MB | Fast | Decent |

Download links:
- **vit_h**: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth
- **vit_l**: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth
- **vit_b**: https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth

## 🔧 Troubleshooting

### CUDA Out of Memory

Use a smaller SAM model:
```python
segmentor = CarSegmentor(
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

## 🙏 Acknowledgments

- [Segment Anything Model (SAM)](https://github.com/facebookresearch/segment-anything) by Meta AI
- [YOLOv8](https://github.com/ultralytics/ultralytics) by Ultralytics