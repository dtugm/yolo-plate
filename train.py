"""
Complete YOLOv8 Training Script with Roboflow Integration
Trains a custom license plate detector using your Roboflow dataset
"""

import os
import yaml
import shutil
from pathlib import Path
from datetime import datetime
from roboflow import Roboflow
from ultralytics import YOLO
import torch

class YOLOTrainer:
    """
    Complete training pipeline for YOLOv8 with Roboflow
    """
    
    def __init__(self, config_path: str = "config.yaml"):
        """
        Initialize trainer with configuration
        
        Args:
            config_path: Path to config.yaml file
        """
        print("=" * 70)
        print("YOLOv8 Training Pipeline - Roboflow Integration")
        print("=" * 70)
        
        # Load configuration
        with open(config_path, 'r') as f:
            self.config = yaml.safe_load(f)
        
        # Setup directories
        self.setup_directories()
        
        # Check GPU availability
        self.check_gpu()
        
        print("\n✓ Trainer initialized successfully")
    
    def setup_directories(self):
        """Create necessary directories"""
        dirs = ['datasets', 'runs', 'weights', 'logs']
        for dir_name in dirs:
            os.makedirs(dir_name, exist_ok=True)
        print("✓ Directories created")
    
    def check_gpu(self):
        """Check GPU availability and setup"""
        if torch.cuda.is_available():
            gpu_count = torch.cuda.device_count()
            gpu_name = torch.cuda.get_device_name(0)
            print(f"\n✓ GPU Available: {gpu_name}")
            print(f"  Number of GPUs: {gpu_count}")
            print(f"  CUDA Version: {torch.version.cuda}")
        else:
            print("\n⚠ No GPU detected - Training will use CPU (slower)")
            self.config['hardware']['device'] = 'cpu'
    
    def download_dataset(self):
        """
        Download dataset from Roboflow
        
        Returns:
            Path to dataset.yaml file
        """
        print("\n" + "=" * 70)
        print("Downloading Dataset from Roboflow")
        print("=" * 70)
        
        rf_config = self.config['roboflow']
        
        # Initialize Roboflow
        rf = Roboflow(api_key=rf_config['api_key'])
        
        # Get project
        project = rf.workspace(rf_config['workspace']).project(rf_config['project'])
        
        # Get version
        version = project.version(rf_config['version'])
        
        # Download dataset
        print(f"\nDownloading {rf_config['project']} v{rf_config['version']}...")
        dataset = version.download(
            model_format=rf_config['format'],
            location="datasets"
        )
        
        dataset_path = dataset.location
        data_yaml = os.path.join(dataset_path, "data.yaml")
        
        print(f"✓ Dataset downloaded to: {dataset_path}")
        print(f"✓ Data config: {data_yaml}")
        
        # Display dataset info
        self.display_dataset_info(data_yaml)
        
        return data_yaml
    
    def display_dataset_info(self, data_yaml: str):
        """
        Display dataset information
        
        Args:
            data_yaml: Path to data.yaml file
        """
        with open(data_yaml, 'r') as f:
            data = yaml.safe_load(f)
        
        print("\n" + "-" * 70)
        print("Dataset Information:")
        print("-" * 70)
        print(f"Classes: {data.get('names', [])}")
        print(f"Number of classes: {data.get('nc', 0)}")
        
        # Count images
        train_path = data.get('train', '')
        val_path = data.get('val', '')
        
        if os.path.exists(train_path):
            train_images = len([f for f in os.listdir(train_path) 
                              if f.endswith(('.jpg', '.jpeg', '.png'))])
            print(f"Training images: {train_images}")
        
        if os.path.exists(val_path):
            val_images = len([f for f in os.listdir(val_path) 
                            if f.endswith(('.jpg', '.jpeg', '.png'))])
            print(f"Validation images: {val_images}")
        
        print("-" * 70)
    
    def setup_model(self):
        """
        Setup YOLOv8 model
        
        Returns:
            YOLO model instance
        """
        print("\n" + "=" * 70)
        print("Setting up YOLOv8 Model")
        print("=" * 70)
        
        model_config = self.config['model']
        architecture = model_config['architecture']
        
        if model_config['pretrained']:
            model_path = f"{architecture}.pt"
            print(f"Loading pretrained model: {model_path}")
        else:
            model_path = f"{architecture}.yaml"
            print(f"Creating model from scratch: {model_path}")
        
        model = YOLO(model_path)
        
        print(f"✓ Model loaded: {architecture}")
        print(f"  Input size: {model_config['input_size']}x{model_config['input_size']}")
        
        return model
    
    def train(self, data_yaml: str, model: YOLO):
        """
        Train the model
        
        Args:
            data_yaml: Path to dataset configuration
            model: YOLO model instance
        """
        print("\n" + "=" * 70)
        print("Starting Training")
        print("=" * 70)
        
        train_config = self.config['training']
        val_config = self.config['validation']
        hw_config = self.config['hardware']
        path_config = self.config['paths']
        
        # Training arguments
        train_args = {
            # Data
            'data': data_yaml,
            'imgsz': self.config['model']['input_size'],
            
            # Training
            'epochs': train_config['epochs'],
            'batch': train_config['batch_size'],
            'lr0': train_config['learning_rate'],
            'patience': train_config['patience'],
            
            # Optimizer
            'optimizer': train_config['optimizer'],
            'momentum': train_config['momentum'],
            'weight_decay': train_config['weight_decay'],
            
            # Augmentation
            'augment': train_config['augment'],
            'hsv_h': train_config['hsv_h'],
            'hsv_s': train_config['hsv_s'],
            'hsv_v': train_config['hsv_v'],
            'degrees': train_config['degrees'],
            'translate': train_config['translate'],
            'scale': train_config['scale'],
            'shear': train_config['shear'],
            'perspective': train_config['perspective'],
            'flipud': train_config['flipud'],
            'fliplr': train_config['fliplr'],
            'mosaic': train_config['mosaic'],
            'mixup': train_config['mixup'],
            
            # Loss
            'box': train_config['box'],
            'cls': train_config['cls'],
            'dfl': train_config['dfl'],
            
            # Validation
            'conf': val_config['conf_threshold'],
            'iou': val_config['iou_threshold'],
            'max_det': val_config['max_det'],
            
            # Hardware
            'device': hw_config['device'],
            'workers': hw_config['workers'],
            'amp': hw_config['amp'],
            
            # Paths
            'project': path_config['project'],
            'name': path_config['name'],
            'exist_ok': path_config['exist_ok'],
            
            # Logging
            'save_period': self.config['logging']['save_period'],
            'verbose': self.config['logging']['verbose'],
        }
        
        print("\nTraining Configuration:")
        print("-" * 70)
        for key, value in train_args.items():
            print(f"  {key}: {value}")
        print("-" * 70)
        
        # Start training
        print(f"\n🚀 Training started at {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)
        
        results = model.train(**train_args)
        
        print("\n" + "=" * 70)
        print("✓ Training Complete!")
        print("=" * 70)
        
        return results
    
    def save_best_model(self, model: YOLO):
        """
        Save the best trained model
        
        Args:
            model: Trained YOLO model
        """
        print("\n" + "=" * 70)
        print("Saving Best Model")
        print("=" * 70)
        
        # Find the best weights
        project_dir = self.config['paths']['project']
        name = self.config['paths']['name']
        
        # Look for the latest training run
        train_dir = Path(project_dir) / name
        
        if not train_dir.exists():
            # Find the latest run with incrementing number
            runs = sorted(Path(project_dir).glob(f"{name}*"))
            if runs:
                train_dir = runs[-1]
        
        best_weights = train_dir / "weights" / "best.pt"
        last_weights = train_dir / "weights" / "last.pt"
        
        if best_weights.exists():
            # Copy to main weights directory
            save_dir = Path(self.config['paths']['save_dir'])
            timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
            
            best_save_path = save_dir / f"best_{timestamp}.pt"
            last_save_path = save_dir / f"last_{timestamp}.pt"
            
            shutil.copy(best_weights, best_save_path)
            shutil.copy(last_weights, last_save_path)
            
            print(f"✓ Best weights saved to: {best_save_path}")
            print(f"✓ Last weights saved to: {last_save_path}")
            
            # Also save with simple name
            simple_best = save_dir / "license_plate_best.pt"
            shutil.copy(best_weights, simple_best)
            print(f"✓ Best weights also saved as: {simple_best}")
            
            return str(best_save_path)
        else:
            print("⚠ Best weights not found")
            return None
    
    def run_complete_pipeline(self):
        """
        Run the complete training pipeline
        """
        try:
            # Step 1: Download dataset
            data_yaml = self.download_dataset()
            
            # Step 2: Setup model
            model = self.setup_model()
            
            # Step 3: Train
            results = self.train(data_yaml, model)
            
            # Step 4: Save best model
            best_model_path = self.save_best_model(model)
            
            # Step 5: Display summary
            self.display_training_summary(results, best_model_path)
            
            return best_model_path
            
        except Exception as e:
            print(f"\n❌ Error during training: {str(e)}")
            raise
    
    def display_training_summary(self, results, best_model_path: str):
        """
        Display training summary
        
        Args:
            results: Training results
            best_model_path: Path to best model
        """
        print("\n" + "=" * 70)
        print("TRAINING SUMMARY")
        print("=" * 70)
        
        if hasattr(results, 'results_dict'):
            metrics = results.results_dict
            print("\nFinal Metrics:")
            print("-" * 70)
            for key, value in metrics.items():
                if isinstance(value, (int, float)):
                    print(f"  {key}: {value:.4f}")
        
        print("\n" + "-" * 70)
        print(f"Best Model: {best_model_path}")
        print(f"Training completed at: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
        print("=" * 70)
        
        print("\n📊 Next Steps:")
        print("  1. Run evaluation: python evaluate.py")
        print("  2. Export model: python export_model.py")
        print("  3. Test inference: python inference.py")


def main():
    """
    Main entry point
    """
    # Check if config exists
    if not os.path.exists("config.yaml"):
        print("❌ config.yaml not found!")
        print("Please create config.yaml with your Roboflow credentials")
        return
    
    # Initialize trainer
    trainer = YOLOTrainer("config.yaml")
    
    # Run complete pipeline
    best_model = trainer.run_complete_pipeline()
    
    print("\n✅ Training pipeline completed successfully!")
    print(f"Your trained model is ready at: {best_model}")


if __name__ == "__main__":
    main()
