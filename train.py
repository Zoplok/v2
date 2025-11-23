import os
import yaml
import torch
from ultralytics import YOLO
from pathlib import Path

def load_config():
    """Load configuration from YAML file."""
    with open('data.yaml', 'r') as f:
        return yaml.safe_load(f)

def setup_environment():
    """Setup PyTorch environment and check hardware."""
    print("\n🚀 Setting up training environment...")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda if torch.cuda.is_available() else 'N/A'}")
    
    # Set device
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
    print(f"Using device: {device}")
    
    return device

def train_model():
    """Train YOLOv8 model with advanced configurations."""
    # Setup
    device = setup_environment()
    config = load_config()
    
    print("\n📊 Training Configuration:")
    print(f"- Dataset: {config.get('train')}")
    print(f"- Validation: {config.get('val')}")
    print(f"- Classes: {config.get('names')}")
    
    # Initialize model (you can change this to yolov8n.pt, yolov8m.pt, etc.)
    model = YOLO("yolov8s.pt")
    
    # Training parameters
    training_params = {
        'data': 'data.yaml',
        'epochs': 100,
        'imgsz': 640,
        'batch': 16,
        'device': 0 if torch.cuda.is_available() else 'cpu',
        'workers': 4,
        'name': 'animal-human-detector',
        'patience': 20,  # early stopping patience
        'save': True,    # save checkpoints
        'save_period': 5,  # save checkpoint every 5 epochs
        'exist_ok': False,  # overwrite existing project
        'optimizer': 'auto',  # auto, SGD, Adam, AdamW, etc.
        'seed': 42,      # for reproducibility
        'deterministic': True,
        'single_cls': False,  # treat as single-class dataset
        'rect': False,   # rectangular training
        'cos_lr': False,  # cosine learning rate scheduler
        'close_mosaic': 10,  # disable mosaic augmentation in last 10 epochs
        'resume': False,  # resume training from last.pt
        'amp': True,     # Automatic Mixed Precision (AMP) training
        'fraction': 1.0, # dataset fraction to train on (float)
        'profile': False, # profile ONNX and TensorRT speeds
        'overlap_mask': True,  # masks should overlap during training (segment only)
        'mask_ratio': 4,  # mask downsample ratio (segment only)
        'dropout': 0.0,   # use dropout regularization (classify only)
        'val': True,     # validate during training
        'plots': True,   # save plots during training
    }
    
    # Data augmentation parameters
    augment_params = {
        'hsv_h': 0.015,  # image HSV-Hue augmentation (fraction)
        'hsv_s': 0.7,    # image HSV-Saturation augmentation (fraction)
        'hsv_v': 0.4,    # image HSV-Value augmentation (fraction)
        'degrees': 0.0,  # image rotation (+/- deg)
        'translate': 0.1,  # image translation (+/- fraction)
        'scale': 0.5,    # image scale (+/- gain)
        'shear': 0.0,    # image shear (+/- deg)
        'perspective': 0.0,  # image perspective (+/- fraction), range 0-0.001
        'flipud': 0.0,   # image flip up-down (probability)
        'fliplr': 0.5,   # image flip left-right (probability)
        'mosaic': 1.0,   # image mosaic (probability)
        'mixup': 0.0,    # image mixup (probability)
        'copy_paste': 0.0,  # segment copy-paste (probability)
    }
    
    # Combine all parameters
    training_params.update(augment_params)
    
    # Start training
    print("\n🏋️ Starting training...")
    results = model.train(**training_params)
    
    print("\n✅ Training completed!")
    print(f"Results and model weights saved to: runs/detect/{training_params['name']}")
    
    return results

if __name__ == "__main__":
    train_model()
