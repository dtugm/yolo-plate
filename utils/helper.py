"""
Helper utilities for training and evaluation
"""

import os
import yaml
import json
from pathlib import Path
from typing import Dict, List
import matplotlib.pyplot as plt
import seaborn as sns

def load_config(config_path: str = "config.yaml") -> Dict:
    """
    Load configuration from YAML file
    
    Args:
        config_path: Path to config file
        
    Returns:
        Configuration dictionary
    """
    with open(config_path, 'r') as f:
        return yaml.safe_load(f)

def save_config(config: Dict, output_path: str):
    """
    Save configuration to YAML file
    
    Args:
        config: Configuration dictionary
        output_path: Output file path
    """
    with open(output_path, 'w') as f:
        yaml.dump(config, f, default_flow_style=False)

def plot_training_curves(results_dir: str):
    """
    Plot training curves from results
    
    Args:
        results_dir: Directory containing results.csv
    """
    import pandas as pd
    
    results_csv = Path(results_dir) / "results.csv"
    
    if not results_csv.exists():
        print(f"Results file not found: {results_csv}")
        return
    
    # Load results
    df = pd.read_csv(results_csv)
    df.columns = df.columns.str.strip()
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle('Training Curves', fontsize=16)
    
    # Plot metrics
    metrics = [
        ('train/box_loss', 'Box Loss'),
        ('train/cls_loss', 'Class Loss'),
        ('metrics/mAP50', 'mAP@0.5'),
        ('metrics/mAP50-95', 'mAP@0.5:0.95')
    ]
    
    for ax, (metric, title) in zip(axes.flat, metrics):
        if metric in df.columns:
            ax.plot(df['epoch'], df[metric])
            ax.set_title(title)
            ax.set_xlabel('Epoch')
            ax.set_ylabel(title)
            ax.grid(True)
    
    plt.tight_layout()
    
    # Save
    output_path = Path(results_dir) / "training_curves.png"
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    print(f"✓ Training curves saved to: {output_path}")
    
    plt.close()

def calculate_model_size(model_path: str):
    """
    Calculate model file size
    
    Args:
        model_path: Path to model file
        
    Returns:
        Size in MB
    """
    size_bytes = os.path.getsize(model_path)
    size_mb = size_bytes / (1024 * 1024)
    return size_mb

def compare_models(model_paths: List[str]):
    """
    Compare multiple models
    
    Args:
        model_paths: List of model paths
    """
    print("\n" + "=" * 70)
    print("MODEL COMPARISON")
    print("=" * 70)
    
    for model_path in model_paths:
        if os.path.exists(model_path):
            size = calculate_model_size(model_path)
            print(f"\n{Path(model_path).name}")
            print(f"  Size: {size:.2f} MB")
        else:
            print(f"\n{model_path}: Not found")
    
    print("=" * 70)
