"""
Inference Script
Test trained model on new images
"""

import os
import cv2
from pathlib import Path
from ultralytics import YOLO
import numpy as np

class InferenceEngine:
    """
    Run inference with trained model
    """
    
    def __init__(self, model_path: str, conf_threshold: float = 0.25):
        """
        Initialize inference engine
        
        Args:
            model_path: Path to trained model
            conf_threshold: Confidence threshold
        """
        self.model = YOLO(model_path)
        self.conf_threshold = conf_threshold
        
        print("=" * 70)
        print("Inference Engine")
        print("=" * 70)
        print(f"Model: {model_path}")
        print(f"Confidence threshold: {conf_threshold}")
    
    def predict_image(self, image_path: str, save: bool = True):
        """
        Run prediction on single image
        
        Args:
            image_path: Path to image
            save: Whether to save annotated image
            
        Returns:
            Results object
        """
        print(f"\nProcessing: {image_path}")
        
        # Run inference
        results = self.model.predict(
            source=image_path,
            conf=self.conf_threshold,
            save=save,
            show_labels=True,
            show_conf=True,
            line_width=2
        )
        
        # Display detections
        for r in results:
            boxes = r.boxes
            print(f"  Detected {len(boxes)} object(s)")
            
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])
                coords = box.xyxy[0].tolist()
                
                print(f"    - Class: {r.names[cls]}, Confidence: {conf:.2f}")
                print(f"      Bbox: {coords}")
        
        return results
    
    def predict_batch(self, input_dir: str, output_dir: str = "runs/predict"):
        """
        Run prediction on directory of images
        
        Args:
            input_dir: Input directory
            output_dir: Output directory
        """
        print(f"\nBatch prediction on: {input_dir}")
        
        # Get all images
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        images = [
            str(p) for p in Path(input_dir).glob('*')
            if p.suffix.lower() in image_extensions
        ]
        
        print(f"Found {len(images)} image(s)")
        
        # Run batch prediction
        results = self.model.predict(
            source=images,
            conf=self.conf_threshold,
            save=True,
            project=output_dir,
            name='batch',
            show_labels=True,
            show_conf=True
        )
        
        print(f"\n✓ Results saved to: {output_dir}/batch")
        
        return results
    
    def predict_video(self, video_path: str, output_path: str = None):
        """
        Run prediction on video
        
        Args:
            video_path: Path to video
            output_path: Output video path
        """
        print(f"\nProcessing video: {video_path}")
        
        if output_path is None:
            output_path = f"runs/predict/{Path(video_path).stem}_result.mp4"
        
        # Run inference
        results = self.model.predict(
            source=video_path,
            conf=self.conf_threshold,
            save=True,
            show_labels=True,
            show_conf=True,
            stream=True
        )
        
        # Process stream
        for r in results:
            pass  # Results are automatically saved
        
        print(f"✓ Video saved to: {output_path}")


def main():
    """
    Main entry point
    """
    # Find model
    weights_dir = Path("weights")
    simple_model = weights_dir / "license_plate_best.pt"
    
    if simple_model.exists():
        model_path = str(simple_model)
    else:
        models = sorted(weights_dir.glob("best_*.pt"))
        if not models:
            print("❌ No trained model found")
            print("Please train a model first: python train.py")
            return
        model_path = str(models[-1])
    
    # Initialize engine
    engine = InferenceEngine(model_path, conf_threshold=0.25)
    
    # Example usage
    print("\n" + "=" * 70)
    print("INFERENCE OPTIONS")
    print("=" * 70)
    print("1. Single image: engine.predict_image('path/to/image.jpg')")
    print("2. Batch: engine.predict_batch('path/to/images/')")
    print("3. Video: engine.predict_video('path/to/video.mp4')")
    print("=" * 70)
    
    # # Test on sample if available
    # test_dir = Path("datasets")
    # if test_dir.exists():
    #     dataset_dirs = list(test_dir.glob("*"))
    #     if dataset_dirs:
    #         val_dir = dataset_dirs[0] / "valid" / "images"
    #         if val_dir.exists():
    #             print(f"\n🧪 Running test on validation set...")
    #             engine.predict_batch(str(val_dir))

    # Test on video
    engine.predict_video('datasets/video/Jalan-Utama-Crop.mp4')


if __name__ == "__main__":
    main()
