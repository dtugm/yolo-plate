"""
Model Evaluation Script
Evaluates trained YOLOv8 model on validation set
"""

import os
import yaml
from pathlib import Path
from ultralytics import YOLO
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

class ModelEvaluator:
    """
    Evaluate trained YOLOv8 model
    """
    
    def __init__(self, model_path: str, data_yaml: str):
        """
        Initialize evaluator
        
        Args:
            model_path: Path to trained model weights
            data_yaml: Path to dataset configuration
        """
        self.model_path = model_path
        self.data_yaml = data_yaml
        
        print("=" * 70)
        print("Model Evaluation")
        print("=" * 70)
        
        # Load model
        print(f"\nLoading model: {model_path}")
        self.model = YOLO(model_path)
        print("✓ Model loaded successfully")
    
    def evaluate(self):
        """
        Run evaluation on validation set
        """
        print("\n" + "=" * 70)
        print("Running Evaluation")
        print("=" * 70)
        
        # Validate
        results = self.model.val(
            data=self.data_yaml,
            imgsz=640,
            batch=16,
            conf=0.25,
            iou=0.45,
            plots=True,
            save_json=True,
            save_hybrid=True
        )
        
        # Display metrics
        self.display_metrics(results)
        
        return results
    
    def display_metrics(self, results):
        """
        Display evaluation metrics
        
        Args:
            results: Validation results
        """
        print("\n" + "=" * 70)
        print("EVALUATION METRICS")
        print("=" * 70)
        
        # Extract metrics
        metrics = {
            'Precision': results.box.p[0] if hasattr(results.box, 'p') else 0,
            'Recall': results.box.r[0] if hasattr(results.box, 'r') else 0,
            'mAP50': results.box.map50 if hasattr(results.box, 'map50') else 0,
            'mAP50-95': results.box.map if hasattr(results.box, 'map') else 0,
        }
        
        print("\nOverall Performance:")
        print("-" * 70)
        for metric, value in metrics.items():
            print(f"  {metric:.<30} {value:.4f}")
        print("-" * 70)
        
        # Save metrics
        self.save_metrics(metrics)
    
    def save_metrics(self, metrics: dict):
        """
        Save metrics to file
        
        Args:
            metrics: Dictionary of metrics
        """
        os.makedirs('logs', exist_ok=True)
        
        timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
        metrics_file = f"logs/evaluation_{timestamp}.yaml"
        
        with open(metrics_file, 'w') as f:
            yaml.dump(metrics, f)
        
        print(f"\n✓ Metrics saved to: {metrics_file}")


def main():
    """
    Main entry point
    """
    # Find latest trained model
    weights_dir = Path("weights")
    
    if not weights_dir.exists():
        print("❌ No weights directory found")
        return
    
    # Get latest best model
    models = sorted(weights_dir.glob("best_*.pt"))
    
    if not models:
        # Try simple name
        simple_model = weights_dir / "license_plate_best.pt"
        if simple_model.exists():
            model_path = str(simple_model)
        else:
            print("❌ No trained model found")
            return
    else:
        model_path = str(models[-1])
    
    print(f"Using model: {model_path}")
    
    # Find dataset
    dataset_dirs = list(Path("datasets").glob("*"))
    if not dataset_dirs:
        print("❌ No dataset found")
        return
    
    # data_yaml = dataset_dirs[0] / "data.yaml"
    data_yaml = Path("datasets/data.yaml")
    
    if not data_yaml.exists():
        print(data_yaml)
        print("❌ data.yaml not found")
        return
    
    # Evaluate
    evaluator = ModelEvaluator(model_path, str(data_yaml))
    results = evaluator.evaluate()
    
    print("\n✅ Evaluation complete!")


if __name__ == "__main__":
    main()
