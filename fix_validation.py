import os
import shutil
from pathlib import Path

def copy_missing_labels():
    # Create validation labels directory if it doesn't exist
    valid_labels_dir = Path('valid/labels')
    valid_labels_dir.mkdir(parents=True, exist_ok=True)
    
    # Get list of validation images
    valid_images = list(Path('valid/images').glob('*.*'))
    
    # Find corresponding label files in train or test directories
    for img_path in valid_images:
        # Try to find label in train directory
        train_label = Path('train/labels') / f"{img_path.stem}.txt"
        test_label = Path('test/labels') / f"{img_path.stem}.txt"
        
        # Copy label file if found
        if train_label.exists():
            shutil.copy(train_label, valid_labels_dir / train_label.name)
            print(f"Copied {train_label} to validation set")
        elif test_label.exists():
            shutil.copy(test_label, valid_labels_dir / test_label.name)
            print(f"Copied {test_label} to validation set")
        else:
            print(f"Warning: No label found for {img_path.name}")
    
    print(f"\nCopied {len(list(valid_labels_dir.glob('*.*')))} label files to validation set")

if __name__ == "__main__":
    print("Fixing validation set...")
    copy_missing_labels()
    print("Done!")
