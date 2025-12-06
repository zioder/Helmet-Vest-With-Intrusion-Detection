import sys
import argparse
import torch
from multiprocessing import freeze_support
from pathlib import Path
from ultralytics import YOLO


def main():
    # Parse command line arguments
    parser = argparse.ArgumentParser(description="Train YOLO PPE Detection Model")
    parser.add_argument("--resume", action="store_true", help="Resume training from last checkpoint")
    args = parser.parse_args()

    print("=== Python info ===")
    print("Python executable:", sys.executable)
    print("Python version:", sys.version)

    print("\n=== Torch / CUDA info ===")
    print("Torch version:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
    print("CUDA device count:", torch.cuda.device_count())
    if torch.cuda.is_available():
        print("GPU 0:", torch.cuda.get_device_name(0))
    else:
        print("No CUDA device visible to this Python.")

    # If no CUDA, stop early so you don't waste time training on CPU by mistake
    if not torch.cuda.is_available():
        print("\nERROR: CUDA is not available in this Python environment. "
              "Make sure you are using the Python that has GPU support.")
        sys.exit(1)

    # Check if resuming from checkpoint
    checkpoint_path = Path("runs/detect/ppe_train_v2/weights/last.pt")
    
    if args.resume:
        if checkpoint_path.exists():
            print(f"\n=== Resuming training from {checkpoint_path} ===")
            model = YOLO(str(checkpoint_path))
            results = model.train(resume=True)
        else:
            print(f"\nERROR: No checkpoint found at {checkpoint_path}")
            print("Starting fresh training instead...")
            args.resume = False
    
    if not args.resume:
        print("\n=== Starting YOLO training on GPU 0 ===")
        
        # Load pretrained YOLO11m (medium model - good speed/accuracy for RTX 4060)
        model = YOLO("yolo11m.pt")  # Medium model - fast inference on RTX 4060

        # Train with optimized settings for RTX 4060 8GB VRAM (speed + accuracy)
        results = model.train(
            data="D:/Helmet-Vest/data/data.yaml",  # Absolute path to data config
            epochs=100,                             # More epochs for better convergence
            imgsz=640,                              # Keep 640 for fast inference
            device=0,                               # GPU 0
            batch=16,                               # Good batch size for 8GB VRAM
            patience=30,                            # Longer patience before early stopping
            save=True,                              # Save checkpoints
            project="runs/detect",                  # Project directory
            name="ppe_train_v2",                    # New run name
            exist_ok=True,                          # Overwrite existing
            pretrained=True,                        # Use pretrained weights
            optimizer="AdamW",                      # Optimizer
            lr0=0.0005,                             # Lower learning rate for stability
            lrf=0.01,                               # Final learning rate factor
            momentum=0.937,                         # SGD momentum
            weight_decay=0.0005,                    # Weight decay
            warmup_epochs=5,                        # Longer warmup for stability
            warmup_momentum=0.8,                    # Warmup momentum
            box=7.5,                                # Box loss gain
            cls=0.5,                                # Class loss gain
            hsv_h=0.015,                            # HSV-Hue augmentation
            hsv_s=0.7,                              # HSV-Saturation augmentation
            hsv_v=0.4,                              # HSV-Value augmentation
            degrees=15.0,                           # More rotation augmentation
            translate=0.2,                          # More translation augmentation
            scale=0.9,                              # More scale variation
            flipud=0.0,                             # Flip up-down (disabled for PPE)
            fliplr=0.5,                             # Flip left-right
            mosaic=1.0,                             # Mosaic augmentation
            mixup=0.15,                             # Moderate mixup augmentation
            copy_paste=0.1,                         # Copy-paste augmentation for small objects
            close_mosaic=15,                        # Disable mosaic in last 15 epochs
            amp=True,                               # Mixed precision for faster training
            workers=0,                              # Disable multiprocessing workers on Windows
        )

    print("\nTraining finished!")
    print("Best model saved at:", model.trainer.best)
    print("Results directory:", model.trainer.save_dir)


if __name__ == "__main__":
    freeze_support()
    main()