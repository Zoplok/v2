# Animal & Human Detection with YOLOv8

This project demonstrates how to train a YOLOv8 model for detecting humans and animals in images and videos.

## Project Structure
```
dataset/
├── images/
│   ├── train/      # Training images
│   ├── val/        # Validation images
│   └── test/       # Test images (optional)
└── labels/
    ├── train/      # Training labels in YOLO format
    ├── val/        # Validation labels
    └── test/       # Test labels (optional)
```

## Setup

1. Install required packages:
```bash
pip install ultralytics
```

## Training

Run the training script:
```python
from ultralytics import YOLO

# Load YOLOv8 model
model = YOLO("yolov8s.pt")  # or yolov8n.pt, yolov8m.pt, yolov8l.pt, yolov8x.pt

# Train the model
results = model.train(
    data="data.yaml",
    epochs=100,
    imgsz=640,
    batch=16,
    device=0,  # 0 for GPU, 'cpu' for CPU
    name="animal-human-detector"
)
```

## Inference

Run detection on new images:
```python
from ultralytics import YOLO

# Load the trained model
model = YOLO("runs/detect/animal-human-detector/weights/best.pt")

# Run inference
results = model.predict(
    source="test.jpg",  # or folder, 0 for webcam
    conf=0.5,           # confidence threshold
    save=True           # save results
)
```

## Label Format
Each label file should be a .txt file with the same name as the image file, containing one object per line in YOLO format:
```
class_id x_center y_center width height
```
- class_id: 0 for human, 1 for animal
- x_center, y_center: Normalized center coordinates (0-1)
- width, height: Normalized dimensions (0-1)
