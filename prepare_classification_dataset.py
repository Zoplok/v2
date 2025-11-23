import os
import shutil
import random
from pathlib import Path
from sklearn.model_selection import train_test_split

def create_classification_dataset():
    # Define paths
    raw_data_dir = Path('raw_data')
    output_dir = Path('classification_dataset')
    
    # Define splits (train 70%, val 15%, test 15%)
    splits = {
        'train': 0.7,
        'val': 0.15,
        'test': 0.15
    }
    
    # Number of images per class to use (use all available, but balance the classes)
    max_images_per_class = 30  # Since the smallest class has 30 images
    
    # Get all class directories
    class_dirs = [d for d in raw_data_dir.iterdir() if d.is_dir()]
    
    # Create output directories
    for split in splits.keys():
        for class_dir in class_dirs:
            (output_dir / split / class_dir.name).mkdir(parents=True, exist_ok=True)
    
    # Process each class
    for class_dir in class_dirs:
        class_name = class_dir.name
        print(f"Processing class: {class_name}")
        
        # Get all images for this class (limit to max_images_per_class)
        image_files = list((raw_data_dir / class_name).glob('*.jpg'))
        
        # Skip if no images found
        if not image_files:
            print(f"  No images found in {class_dir}")
            continue
            
        # Limit the number of images per class to balance the dataset
        if len(image_files) > max_images_per_class:
            image_files = random.sample(image_files, max_images_per_class)
            
        print(f"Using {len(image_files)} images from {class_name}")
            
        # Split into train/val/test
        train, test = train_test_split(image_files, test_size=splits['test'], random_state=42)
        train, val = train_test_split(train, test_size=splits['val']/(splits['train']+splits['val']), random_state=42)
        
        # Copy files to respective directories
        for split_name, file_list in [('train', train), ('val', val), ('test', test)]:
            for img_path in file_list:
                dest_path = output_dir / split_name / class_name / img_path.name
                shutil.copy(img_path, dest_path)
            print(f"  {split_name.capitalize()}: {len(file_list)} images")
    
    print("\nDataset prepared in classification_dataset")
    print("Directory structure:")
    print("classification_dataset/")
    print("+-- train/")
    for class_name in [d.name for d in Path('classification_dataset/train').iterdir() if d.is_dir()]:
        print(f"|   +-- {class_name}/")
    print("+-- val/")
    for class_name in [d.name for d in Path('classification_dataset/val').iterdir() if d.is_dir()]:
        print(f"|   +-- {class_name}/")
    print("`-- test/")
    for class_name in [d.name for d in Path('classification_dataset/test').iterdir() if d.is_dir()]:
        print(f"    +-- {class_name}/")

if __name__ == "__main__":
    create_classification_dataset()
