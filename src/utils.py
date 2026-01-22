"""
Utility functions
"""
import matplotlib.pyplot as plt
import numpy as np
from typing import List


def visualize_results(
    original: np.ndarray,
    masks: List[np.ndarray],
    result: np.ndarray,
    title: str = "Car Segmentation Results"
):
    """
    Visualize segmentation results
    
    Args:
        original: Original image
        masks: List of segmentation masks
        result: Final result image
        title: Plot title
    """
    n_cols = 2 + len(masks)
    fig, axes = plt.subplots(1, n_cols, figsize=(5 * n_cols, 5))
    
    # Original image
    axes[0].imshow(original)
    axes[0].set_title("Original")
    axes[0].axis('off')
    
    # Masks
    for i, mask in enumerate(masks):
        axes[i + 1].imshow(mask, cmap='gray')
        axes[i + 1].set_title(f"Mask {i+1}")
        axes[i + 1].axis('off')
    
    # Result
    axes[-1].imshow(result)
    axes[-1].set_title("Result")
    axes[-1].axis('off')
    
    plt.suptitle(title)
    plt.tight_layout()
    plt.show()


def download_sam2_checkpoint(model_size: str = "large", save_dir: str = "models"):
    """
    Download SAM 2 checkpoint
    
    Args:
        model_size: Model size ("tiny", "small", "base_plus", "large")
        save_dir: Directory to save checkpoint
    """
    import os
    import urllib.request
    from pathlib import Path
    
    urls = {
        "tiny": "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_tiny.pt",
        "small": "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_small.pt",
        "base_plus": "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_base_plus.pt",
        "large": "https://dl.fbaipublicfiles.com/segment_anything_2/072824/sam2_hiera_large.pt"
    }
    
    configs = {
        "tiny": "sam2_hiera_t.yaml",
        "small": "sam2_hiera_s.yaml",
        "base_plus": "sam2_hiera_b+.yaml",
        "large": "sam2_hiera_l.yaml"
    }
    
    if model_size not in urls:
        raise ValueError(f"Invalid model size. Choose from: {list(urls.keys())}")
    
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    filename = urls[model_size].split("/")[-1]
    save_path = os.path.join(save_dir, filename)
    
    if os.path.exists(save_path):
        print(f"Checkpoint already exists: {save_path}")
        return save_path, configs[model_size]
    
    print(f"Downloading SAM 2 {model_size} checkpoint...")
    urllib.request.urlretrieve(urls[model_size], save_path)
    print(f"Downloaded to: {save_path}")
    
    return save_path, configs[model_size]