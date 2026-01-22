"""
Demo script for car segmentation
"""
import argparse
import sys
from pathlib import Path

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src import CarSegmentor, download_sam2_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Car Segmentation with SAM 2")
    parser.add_argument("--input", type=str, required=True, help="Input image or directory")
    parser.add_argument("--output", type=str, required=True, help="Output path or directory")
    parser.add_argument("--sam-checkpoint", type=str, default=None, help="Path to SAM 2 checkpoint")
    parser.add_argument("--sam-config", type=str, default=None, help="SAM 2 config file")
    parser.add_argument("--sam-model", type=str, default="large", 
                       choices=["tiny", "small", "base_plus", "large"], help="SAM 2 model size")
    parser.add_argument("--background", type=str, default="transparent",
                       help="Background type: transparent, white, black")
    parser.add_argument("--feather", type=int, default=2, help="Edge feathering radius")
    parser.add_argument("--batch", action="store_true", help="Process directory in batch mode")
    
    args = parser.parse_args()
    
    # Download checkpoint if not provided
    if args.sam_checkpoint is None:
        print("No checkpoint provided. Downloading...")
        args.sam_checkpoint, args.sam_config = download_sam2_checkpoint(args.sam_model)
    elif args.sam_config is None:
        raise ValueError("If providing --sam-checkpoint, you must also provide --sam-config")
    
    # Initialize segmentor
    segmentor = CarSegmentor(
        sam_checkpoint=args.sam_checkpoint,
        sam_config=args.sam_config
    )
    
    # Process
    if args.batch:
        segmentor.process_directory(
            args.input, args.output,
            background=args.background,
            feather=args.feather
        )
    else:
        segmentor.process_image(
            args.input, args.output,
            background=args.background,
            feather=args.feather
        )


if __name__ == "__main__":
    main()