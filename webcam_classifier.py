import cv2
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import time

# Load the trained model
def load_model(model_path, class_names, device='cpu'):
    # Use the same model architecture as in training
    model = models.resnet18(weights=None)
    num_ftrs = model.fc.in_features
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

# Image preprocessing
def preprocess_image(image):
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])
    
    # Convert BGR to RGB
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    # Convert to PIL Image
    pil_image = Image.fromarray(image_rgb)
    # Apply transformations
    input_tensor = transform(pil_image)
    # Add batch dimension
    input_batch = input_tensor.unsqueeze(0)
    
    return input_batch

def main():
    # Class names (must match training)
    class_names = ['Bird', 'Cat', 'Dog', 'Horse', 'cow']
    
    # Set device
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load the model
    model_path = 'saved_models/animal_classifier.pth'
    print("Loading model...")
    model = load_model(model_path, class_names, device)
    print("Model loaded successfully!")
    
    # Initialize webcam
    cap = cv2.VideoCapture(0)
    
    # Set a lower resolution for faster processing
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)
    
    # FPS counter
    prev_time = 0
    font = cv2.FONT_HERSHEY_SIMPLEX
    
    print("\nStarting webcam...")
    print("Press 'q' to quit")
    
    while True:
        # Capture frame-by-frame
        ret, frame = cap.read()
        if not ret:
            print("Failed to capture frame")
            break
            
        # Calculate FPS
        current_time = time.time()
        fps = 1 / (current_time - prev_time)
        prev_time = current_time
        
        # Preprocess the frame
        input_batch = preprocess_image(frame)
        
        # Make prediction
        with torch.no_grad():
            input_batch = input_batch.to(device)
            outputs = model(input_batch)
            probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
            confidence, preds = torch.max(probabilities, 0)
            
        # Get prediction and confidence
        pred_class = class_names[preds]
        confidence = confidence.item() * 100  # Convert to percentage
        
        # Only show predictions with high confidence
        if confidence > 70:  # 70% confidence threshold
            # Display the prediction
            label = f"{pred_class} ({confidence:.1f}%)"
            
            # Draw rectangle and text
            cv2.putText(frame, label, (10, 30), font, 1, (0, 255, 0), 2, cv2.LINE_AA)
        
        # Display FPS
        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 70), font, 0.7, (0, 255, 0), 2)
        
        # Display the resulting frame
        cv2.imshow('Animal Classifier', frame)
        
        # Break the loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    
    # Release the capture and close windows
    cap.release()
    cv2.destroyAllWindows()
    print("Webcam closed")

if __name__ == "__main__":
    main()
