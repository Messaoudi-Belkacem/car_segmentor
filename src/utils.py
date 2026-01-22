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


def download_sam_checkpoint(model_type: str = "vit_h", save_dir: str = "models"):
    """
    Download SAM checkpoint
    
    Args:
        model_type: Model type ("vit_h", "vit_l", or "vit_b")
        save_dir: Directory to save checkpoint
    """
    import os
    import urllib.request
    from pathlib import Path
    
    urls = {
        "vit_h": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth",
        "vit_l": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_l_0b3195.pth",
        "vit_b": "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_b_01ec64.pth"
    }
    
    if model_type not in urls:
        raise ValueError(f"Invalid model type. Choose from: {list(urls.keys())}")
    
    Path(save_dir).mkdir(parents=True, exist_ok=True)
    
    filename = urls[model_type].split("/")[-1]
    save_path = os.path.join(save_dir, filename)
    
    if os.path.exists(save_path):
        print(f"Checkpoint already exists: {save_path}")
        return save_path
    
    print(f"Downloading {model_type} checkpoint...")
    urllib.request.urlretrieve(urls[model_type], save_path)
    print(f"Downloaded to: {save_path}")
    
    return save_path