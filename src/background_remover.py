"""
Background removal utilities
"""
from typing import Tuple, Optional, Union
import numpy as np
import cv2
from PIL import Image


class BackgroundRemover:
    """Remove background from images using segmentation masks"""
    
    @staticmethod
    def remove_background(
        image: np.ndarray,
        mask: np.ndarray,
        background: Union[str, Tuple[int, int, int]] = "transparent",
        feather: int = 0
    ) -> Image.Image:
        """
        Remove background from image using mask
        
        Args:
            image: Input image (BGR)
            mask: Binary mask (0 or 255)
            background: Background type - "transparent", "white", "black", or RGB tuple
            feather: Edge feathering radius in pixels
            
        Returns:
            PIL Image with background removed
        """
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Ensure mask is binary
        mask = (mask > 127).astype(np.uint8) * 255
        
        # Apply feathering if requested
        if feather > 0:
            mask = cv2.GaussianBlur(mask, (feather * 2 + 1, feather * 2 + 1), 0)
        
        if background == "transparent":
            # Create RGBA image
            b, g, r = cv2.split(image_rgb)
            rgba = cv2.merge([r, g, b, mask])
            return Image.fromarray(rgba, 'RGBA')
        
        else:
            # Create image with solid background
            if background == "white":
                bg_color = (255, 255, 255)
            elif background == "black":
                bg_color = (0, 0, 0)
            else:
                bg_color = background
            
            # Create background
            background_img = np.full_like(image_rgb, bg_color, dtype=np.uint8)
            
            # Blend using mask
            mask_3ch = cv2.merge([mask, mask, mask]) / 255.0
            result = (image_rgb * mask_3ch + background_img * (1 - mask_3ch)).astype(np.uint8)
            
            return Image.fromarray(result, 'RGB')
    
    @staticmethod
    def combine_masks(masks: list) -> np.ndarray:
        """
        Combine multiple masks into one
        
        Args:
            masks: List of binary masks
            
        Returns:
            Combined mask
        """
        if not masks:
            return None
        
        combined = masks[0].copy()
        for mask in masks[1:]:
            combined = cv2.bitwise_or(combined, mask)
        
        return combined
    
    @staticmethod
    def refine_mask(mask: np.ndarray, kernel_size: int = 5) -> np.ndarray:
        """
        Refine mask using morphological operations
        
        Args:
            mask: Input binary mask
            kernel_size: Kernel size for morphological operations
            
        Returns:
            Refined mask
        """
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
        
        # Close small holes
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        
        # Remove small noise
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        
        return mask