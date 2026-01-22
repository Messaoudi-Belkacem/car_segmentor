"""
Main segmentation module using SAM
"""
from typing import List, Tuple, Optional, Union
import numpy as np
import torch
import cv2
from segment_anything import sam_model_registry, SamPredictor
from PIL import Image

from .car_detector import CarDetector
from .background_remover import BackgroundRemover


class CarSegmentor:
    """Car segmentation using YOLO + SAM pipeline"""
    
    def __init__(
        self,
        sam_checkpoint: str,
        sam_model_type: str = "vit_h",
        yolo_model: str = "yolov8n.pt",
        device: Optional[str] = None
    ):
        """
        Initialize car segmentor
        
        Args:
            sam_checkpoint: Path to SAM checkpoint file
            sam_model_type: SAM model type ("vit_h", "vit_l", or "vit_b")
            yolo_model: YOLO model name
            device: Device to use ("cuda" or "cpu")
        """
        if device is None:
            self.device = "cuda" if torch.cuda.is_available() else "cpu"
        else:
            self.device = device
        
        print(f"Loading SAM model ({sam_model_type}) on {self.device}...")
        sam = sam_model_registry[sam_model_type](checkpoint=sam_checkpoint)
        sam.to(device=self.device)
        self.predictor = SamPredictor(sam)
        
        print("Loading YOLO model...")
        self.car_detector = CarDetector(model_name=yolo_model)
        self.bg_remover = BackgroundRemover()
        
    def segment_cars(self, image: np.ndarray) -> Tuple[List[np.ndarray], List[Tuple[int, int, int, int]]]:
        """
        Segment all cars in an image
        
        Args:
            image: Input image (BGR)
            
        Returns:
            Tuple of (list of masks, list of bounding boxes)
        """
        # Detect cars
        boxes = self.car_detector.detect_cars(image)
        
        if not boxes:
            print("No cars detected in the image.")
            return [], []
        
        print(f"Detected {len(boxes)} car(s)")
        
        # Convert image to RGB for SAM
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        
        # Set image for SAM
        self.predictor.set_image(image_rgb)
        
        masks = []
        for i, (x1, y1, x2, y2) in enumerate(boxes):
            print(f"Segmenting car {i+1}/{len(boxes)}...")
            
            # Use bounding box as prompt for SAM
            input_box = np.array([x1, y1, x2, y2])
            
            # Predict mask
            mask, scores, logits = self.predictor.predict(
                box=input_box,
                multimask_output=False
            )
            
            # Convert mask to uint8
            mask_uint8 = (mask[0] * 255).astype(np.uint8)
            
            # Refine mask
            mask_uint8 = self.bg_remover.refine_mask(mask_uint8)
            
            masks.append(mask_uint8)
        
        return masks, boxes
    
    def process_image(
        self,
        image_path: str,
        output_path: Optional[str] = None,
        background: Union[str, Tuple[int, int, int]] = "transparent",
        feather: int = 2,
        combine_cars: bool = True
    ) -> Image.Image:
        """
        Process a single image
        
        Args:
            image_path: Path to input image
            output_path: Path to save output (optional)
            background: Background type
            feather: Edge feathering radius
            combine_cars: Whether to combine all car masks into one
            
        Returns:
            PIL Image with background removed
        """
        # Load image
        image = cv2.imread(image_path)
        if image is None:
            raise ValueError(f"Could not load image: {image_path}")
        
        # Segment cars
        masks, boxes = self.segment_cars(image)
        
        if not masks:
            return None
        
        # Combine or use first mask
        if combine_cars and len(masks) > 1:
            final_mask = self.bg_remover.combine_masks(masks)
        else:
            final_mask = masks[0]
        
        # Remove background
        result = self.bg_remover.remove_background(
            image, final_mask, background=background, feather=feather
        )
        
        # Save if output path provided
        if output_path:
            result.save(output_path)
            print(f"Saved result to {output_path}")
        
        return result
    
    def process_directory(
        self,
        input_dir: str,
        output_dir: str,
        background: Union[str, Tuple[int, int, int]] = "transparent",
        feather: int = 2
    ):
        """
        Process all images in a directory
        
        Args:
            input_dir: Input directory path
            output_dir: Output directory path
            background: Background type
            feather: Edge feathering radius
        """
        import os
        from pathlib import Path
        from tqdm import tqdm
        
        # Create output directory
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        # Get all image files
        image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}
        image_files = [
            f for f in os.listdir(input_dir)
            if Path(f).suffix.lower() in image_extensions
        ]
        
        print(f"Found {len(image_files)} images to process")
        
        # Process each image
        for filename in tqdm(image_files, desc="Processing images"):
            input_path = os.path.join(input_dir, filename)
            output_filename = Path(filename).stem + ".png"
            output_path = os.path.join(output_dir, output_filename)
            
            try:
                self.process_image(
                    input_path, output_path,
                    background=background, feather=feather
                )
            except Exception as e:
                print(f"Error processing {filename}: {e}")