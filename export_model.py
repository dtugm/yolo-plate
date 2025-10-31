"""
Model Export Script
Export trained model to various formats (ONNX, TensorRT, CoreML, etc.)
"""

import os
from pathlib import Path
from ultralytics import YOLO

class ModelExporter:
    """
    Export YOLOv8 model to different formats
    """
    
    def __init__(self, model_path: str):
        """
        Initialize exporter
        
        Args:
            model_path: Path to trained model
        """
        self.model_path = model_path
        self.model = YOLO(model_path)
        
        print("=" * 70)
        print("Model Export")
        print("=" * 70)
        print(f"Model: {model_path}")
    
    def export_onnx(self):
        """Export to ONNX format"""
        print("\n📦 Exporting to ONNX...")
        path = self.model.export(format='onnx', dynamic=True)
        print(f"✓ ONNX model saved: {path}")
        return path
    
    def export_torchscript(self):
        """Export to TorchScript"""
        print("\n📦 Exporting to TorchScript...")
        path = self.model.export(format='torchscript')
        print(f"✓ TorchScript model saved: {path}")
        return path
    
    def export_tensorrt(self):
        """Export to TensorRT (requires TensorRT installed)"""
        print("\n📦 Exporting to TensorRT...")
        try:
            path = self.model.export(format='engine', device='cuda:0')
            print(f"✓ TensorRT model saved: {path}")
            return path
        except Exception as e:
            print(f"⚠ TensorRT export failed: {e}")
            return None
    
    def export_coreml(self):
        """Export to CoreML (for iOS/macOS)"""
        print("\n📦 Exporting to CoreML...")
        try:
            path = self.model.export(format='coreml')
            print(f"✓ CoreML model saved: {path}")
            return path
        except Exception as e:
            print(f"⚠ CoreML export failed: {e}")
            return None
    
    def export_all(self):
        """Export to all supported formats"""
        print("\n" + "=" * 70)
        print("Exporting to All Formats")
        print("=" * 70)
        
        exports = {}
        
        # ONNX (most universal)
        # exports['onnx'] = self.export_onnx()
        
        # TorchScript
        # exports['torchscript'] = self.export_torchscript()
        
        # TensorRT (if available)
        exports['tensorrt'] = self.export_tensorrt()
        
        # CoreML (if available)
        # exports['coreml'] = self.export_coreml()
        
        # Summary
        print("\n" + "=" * 70)
        print("EXPORT SUMMARY")
        print("=" * 70)
        for format_name, path in exports.items():
            status = "✓" if path else "✗"
            print(f"{status} {format_name:.<20} {path or 'Failed'}")
        print("=" * 70)
        
        return exports


def main():
    """
    Main entry point
    """
    # Find latest model
    weights_dir = Path("weights")
    
    if not weights_dir.exists():
        print("❌ No weights directory found")
        return
    
    # Get best model
    simple_model = weights_dir / "license_plate_best.pt"
    
    if simple_model.exists():
        model_path = str(simple_model)
    else:
        models = sorted(weights_dir.glob("best_*.pt"))
        if not models:
            print("❌ No trained model found")
            return
        model_path = str(models[-1])
    
    print(f"Exporting model: {model_path}\n")
    
    # Export
    exporter = ModelExporter(model_path)
    exports = exporter.export_all()
    
    print("\n✅ Export complete!")
    print("\n💡 Usage:")
    print("  - ONNX: Universal format, works with OpenCV, ONNX Runtime")
    print("  - TorchScript: For PyTorch deployment")
    print("  - TensorRT: For NVIDIA GPU inference (fastest)")
    print("  - CoreML: For iOS/macOS apps")


if __name__ == "__main__":
    main()
