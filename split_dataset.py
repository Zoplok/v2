import os
import shutil
from pathlib import Path

def create_validation_set(train_dir='train', valid_dir='valid', valid_ratio=0.2):
    """
    Create a validation set by moving a portion of the training data.
    
    Args:
        train_dir (str): Path to the training directory
        valid_dir (str): Path to the validation directory (will be created)
        valid_ratio (float): Ratio of training data to use for validation (0-1)
    """
    # Create validation directory structure
    valid_path = Path(valid_dir)
    (valid_path / 'images').mkdir(parents=True, exist_ok=True)
    (valid_path / 'labels').mkdir(parents=True, exist_ok=True)
    
    # Get list of all training images
    train_img_dir = Path(train_dir) / 'images'
    all_images = list(train_img_dir.glob('*.*'))
    
    # Calculate number of validation samples
    num_valid = int(len(all_images) * valid_ratio)
    
    # Randomly select validation samples
    import random
    random.seed(42)  # for reproducibility
    valid_images = random.sample(all_images, num_valid)
    
    print(f"Moving {len(valid_images)} images to validation set...")
    
    # Move files to validation directory
    for img_path in valid_images:
        # Move image file
        dest_img = valid_path / 'images' / img_path.name
        shutil.move(str(img_path), str(dest_img))
        
        # Move corresponding label file
        label_path = (Path(train_dir) / 'labels' / img_path.stem).with_suffix('.txt')
        if label_path.exists():
            dest_label = valid_path / 'labels' / label_path.name
            shutil.move(str(label_path), str(dest_label))
    
    print(f"Created validation set with {len(valid_images)} images")
    print(f"Training set now has {len(list((Path(train_dir) / 'images').glob('*.*')))} images")
    print(f"Validation set created at: {valid_path}")

if __name__ == "__main__":
    print("[*] Creating validation set...")
    create_validation_set()
    print("[+] Done!")
