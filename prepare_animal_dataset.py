import os
import shutil
import random
from pathlib import Path
import yaml
from sklearn.model_selection import train_test_split

def create_yolo_dataset():
    # Define paths
    raw_data_dir = Path('raw_data')
    output_dir = Path('animal_dataset')
    
    # Create output directories
    splits = ['train', 'val', 'test']
    for split in splits:
        (output_dir / split / 'images').mkdir(parents=True, exist_ok=True)
        (output_dir / split / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Class mapping
    classes = {
        'Cat': 0,
        'Dog': 1,
        'Bird': 2,
        'cow': 3,
        'Horse': 4
    }
    
    # Collect all images with their class
    data = []
    for class_name, class_id in classes.items():
        class_dir = raw_data_dir / class_name
        if not class_dir.exists():
            print(f"Warning: Directory {class_dir} not found")
            continue
            
        for img_path in class_dir.glob('*.jpg'):
            data.append((img_path, class_id))
    
    # Split data
    train_val, test = train_test_split(data, test_size=0.1, random_state=42)
    train, val = train_test_split(train_val, test_size=0.2, random_state=42)
    
    # Copy files and create labels
    for split_name, split_data in [('train', train), ('val', val), ('test', test)]:
        for img_path, class_id in split_data:
            # Copy image
            dest_img = output_dir / split_name / 'images' / img_path.name
            shutil.copy(img_path, dest_img)
            
            # Create label file
            label_path = output_dir / split_name / 'labels' / f"{img_path.stem}.txt"
            with open(label_path, 'w') as f:
                # YOLO format: class_id x_center y_center width height (all normalized 0-1)
                # For now, we'll create dummy bounding boxes (entire image)
                # In a real scenario, you'd need actual bounding box annotations
                f.write(f"{class_id} 0.5 0.5 1.0 1.0\n")
    
    # Create data.yaml
    class_names = [k for k in classes.keys()]
    data_yaml = {
        'train': str(output_dir / 'train/images'),
        'val': str(output_dir / 'val/images'),
        'test': str(output_dir / 'test/images'),
        'nc': len(classes),
        'names': class_names
    }
    
    with open(output_dir / 'data.yaml', 'w') as f:
        yaml.dump(data_yaml, f, default_flow_style=False)
    
    print(f"Dataset prepared in {output_dir}")
    print(f"Classes: {class_names}")
    print(f"Train: {len(train)} images")
    print(f"Val: {len(val)} images")
    print(f"Test: {len(test)} images")

if __name__ == "__main__":
    create_yolo_dataset()
