import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import torch.nn.functional as F
import os
import sys

def load_model(model_path, class_names, device='cpu'):
    # Use the same model architecture as in training
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
    # Match the model architecture used in training
    model.fc = nn.Sequential(
        nn.Dropout(0.5),
        nn.Linear(num_ftrs, len(class_names))
    )
    
    # Load the saved state dictionary
    state_dict = torch.load(model_path, map_location=device)
    
    # Handle the case where the model was saved with DataParallel
    if all(key.startswith('module.') for key in state_dict.keys()):
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in state_dict.items():
            name = k[7:]  # remove 'module.' prefix
            new_state_dict[name] = v
        state_dict = new_state_dict
    
    # Load the state dict
    model.load_state_dict(state_dict)
    model = model.to(device)
    model.eval()
    return model

def predict(image_path, model, class_names, device='cpu'):
    # Preprocess image
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0).to(device)
    
    # Make prediction
    with torch.no_grad():
        outputs = model(image_tensor)
        probabilities = F.softmax(outputs, dim=1)
        confidence, preds = torch.max(probabilities, 1)
    
    return class_names[preds[0]], confidence.item()

if __name__ == "__main__":
    import argparse
    import os
    
    # Define class names (must match training)
    class_names = ['Bird', 'Cat', 'Dog', 'Horse', 'cow']
    
    # Set up argument parser
    parser = argparse.ArgumentParser(description='Test animal classifier')
    parser.add_argument('image_path', type=str, help='Path to test image or directory containing test images')
    parser.add_argument('--model', type=str, default='saved_models/animal_classifier.pth', 
                       help='Path to trained model')
    args = parser.parse_args()
    
    
    # Check if model exists
    if not os.path.exists(args.model):
        print(f"Error: Model not found at {args.model}")
        print("Please train the model first using train_classifier.py")
        exit(1)
    
    # Set device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    
    # Load model
    model = load_model(args.model, class_names, device)
    
    # Make prediction
    try:
        pred_class, confidence = predict(args.image_path, model, class_names, device)
        print(f"\n=== Prediction Result ===")
        print(f"Image: {os.path.basename(args.image_path)}")
        print(f"Predicted class: {pred_class}")
        print(f"Confidence: {confidence*100:.1f}%")
        print("\nAll class probabilities:")
        
        # Get probabilities for all classes
        transform = transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ])
        
        image = Image.open(args.image_path).convert('RGB')
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            outputs = model(image_tensor)
            probabilities = F.softmax(outputs, dim=1)
            
            # Print probabilities for all classes
            for i, class_name in enumerate(class_names):
                print(f"{class_name}: {probabilities[0][i].item()*100:.1f}%")
                
    except Exception as e:
        print(f"\nError processing image: {e}")
        import traceback
        traceback.print_exc()
