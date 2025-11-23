import os
import shutil
import random
import yaml
from pathlib import Path
from tqdm import tqdm
from sklearn.model_selection import train_test_split

class DatasetPreparer:
    def __init__(self, config_path='data.yaml'):
        """Initialize the dataset preparer with configuration."""
        self.config = self.load_config(config_path)
        self.classes = self.config['names']
        self.class_to_id = {name: idx for idx, name in enumerate(self.classes)}
        
        # Create necessary directories
        self.base_dir = Path.cwd()
        self.raw_data_dir = self.base_dir / 'raw_data'
        self.dataset_dir = self.base_dir / 'dataset'
        self.image_dirs = {
            'train': self.dataset_dir / 'images' / 'train',
            'val': self.dataset_dir / 'images' / 'val',
            'test': self.dataset_dir / 'images' / 'test'
        }
        self.label_dirs = {
            'train': self.dataset_dir / 'labels' / 'train',
            'val': self.dataset_dir / 'labels' / 'val',
            'test': self.dataset_dir / 'labels' / 'test'
        }
        
        # Create directories
        self.create_directories()
    
    def load_config(self, config_path):
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            return yaml.safe_load(f)
    
    def create_directories(self):
        """Create necessary directories for the dataset."""
        # Create raw data directory if it doesn't exist
        self.raw_data_dir.mkdir(exist_ok=True)
        
        # Create dataset structure
        for split in ['train', 'val', 'test']:
            self.image_dirs[split].mkdir(parents=True, exist_ok=True)
            self.label_dirs[split].mkdir(parenters=True, exist_ok=True)
    
    def organize_dataset(self, split_ratio=(0.7, 0.2, 0.1)):
        """
        Organize the dataset into train/val/test splits.
        
        Args:
            split_ratio: Tuple of (train, val, test) ratios
        """
        print("🔍 Scanning raw data directory...")
        
        # Get all image files
        image_extensions = ['.jpg', '.jpeg', '.png', '.bmp']
        all_images = []
        
        for ext in image_extensions:
            all_images.extend(list(self.raw_data_dir.glob(f'**/*{ext}')))
            all_images.extend(list(self.raw_data_dir.glob(f'**/*{ext.upper()}')))
        
        if not all_images:
            print("❌ No images found in raw_data directory!")
            print(f"Please place your images in: {self.raw_data_dir}")
            print("Each class should be in its own subdirectory (e.g., raw_data/dog/, raw_data/cat/)")
            return
        
        print(f"Found {len(all_images)} images in {self.raw_data_dir}")
        
        # Split dataset
        train_val, test = train_test_split(
            all_images, 
            test_size=split_ratio[2], 
            random_state=42
        )
        train, val = train_test_split(
            train_val,
            test_size=split_ratio[1]/(1-split_ratio[2]),
            random_state=42
        )
        
        print(f"\n📊 Dataset split:")
        print(f"- Training: {len(train)} images ({len(train)/len(all_images):.1%})")
        print(f"- Validation: {len(val)} images ({len(val)/len(all_images):.1%})")
        print(f"- Test: {len(test)} images ({len(test)/len(all_images):.1%})")
        
        # Copy files to respective directories
        print("\n📂 Organizing dataset...")
        self._copy_files(train, 'train')
        self._copy_files(val, 'val')
        self._copy_files(test, 'test')
        
        print("\n✅ Dataset organization complete!")
        print(f"Dataset saved to: {self.dataset_dir}")
    
    def _copy_files(self, files, split):
        """Copy files to their respective directories."""
        for img_path in tqdm(files, desc=f"Processing {split} set"):
            # Get class name from parent directory
            class_name = img_path.parent.name.lower()
            
            # Skip if not in our classes
            if class_name not in self.class_to_id:
                print(f"\n⚠️ Warning: Class '{class_name}' not in config. Skipping {img_path}")
                continue
            
            # Create symlinks (to save disk space)
            dest_img = self.image_dirs[split] / img_path.name
            if not dest_img.exists():
                os.symlink(img_path.resolve(), dest_img)
            
            # Create empty label file if it doesn't exist
            label_path = self.label_dirs[split] / f"{img_path.stem}.txt"
            if not label_path.exists():
                label_path.touch()
    
    def verify_dataset(self):
        """Verify that the dataset is properly organized."""
        print("\n🔍 Verifying dataset...")
        
        for split in ['train', 'val', 'test']:
            images = list(self.image_dirs[split].glob('*'))
            labels = list(self.label_dirs[split].glob('*.txt'))
            
            print(f"\n{split.upper()} SET:")
            print(f"- Images: {len(images)}")
            print(f"- Labels: {len(labels)}")
            
            # Check for missing labels
            image_stems = {img.stem for img in images}
            label_stems = {label.stem for label in labels}
            missing_labels = image_stems - label_stems
            
            if missing_labels:
                print(f"⚠️  Warning: {len(missing_labels)} images are missing labels")
            
            # Print class distribution
            class_counts = {class_name: 0 for class_name in self.classes}
            for label_file in self.label_dirs[split].glob('*.txt'):
                with open(label_file, 'r') as f:
                    for line in f:
                        try:
                            class_id = int(line.strip().split()[0])
                            if 0 <= class_id < len(self.classes):
                                class_counts[self.classes[class_id]] += 1
                        except (IndexError, ValueError):
                            continue
            
            print("\nClass distribution:")
            for class_name, count in class_counts.items():
                print(f"- {class_name}: {count} objects")

if __name__ == "__main__":
    print("🐾 YOLOv8 Dataset Preparation Tool 🐾\n")
    
    preparer = DatasetPreparer()
    
    print("📂 Expected directory structure:")
    print("camera/")
    print("├── raw_data/           # Your raw images go here")
    print("│   ├── human/         # Put human images here")
    print("│   ├── cat/           # Put cat images here")
    print("│   ├── dog/           # And so on...")
    print("│   ├── bird/")
    print("│   ├── cow/")
    print("│   └── horse/")
    print("├── dataset/           # Will be created automatically")
    print("│   ├── images/")
    print("│   └── labels/")
    print("├── data.yaml          # Dataset configuration")
    print("└── prepare_dataset.py # This script\n")
    
    input("👉 Press Enter to start organizing the dataset (make sure to place your images in raw_data/ first)...")
    
    # Organize dataset with 70% train, 20% val, 10% test split
    preparer.organize_dataset(split_ratio=(0.7, 0.2, 0.1))
    
    # Verify the dataset
    preparer.verify_dataset()
    
    print("\n🎉 Dataset preparation complete!")
    print("Next steps:")
    print("1. Annotate your images (create label files in dataset/labels/)")
    print("2. Run the training script: python train.py")
    print("\nFor annotation, you can use tools like:")
    print("- LabelImg: https://github.com/heartexlabs/labelImg")
    print("- CVAT: https://github.com/openvinotoolkit/cvat")
    print("- Roboflow: https://roboflow.com/annotate")
