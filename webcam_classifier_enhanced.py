import cv2
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
from PIL import Image
import numpy as np
import time
from collections import deque

class WebcamClassifier:
    def __init__(self, model_path='saved_models/combined_classifier.pth'):
        """Initialize the webcam classifier with combined animal and human detection."""
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        print(f"Using device: {self.device}")
        
        # Class names including human
        self.class_names = ['Bird', 'Cat', 'Dog', 'Horse', 'cow', 'human']
        
        # Load the model
        self.model = self._load_model(model_path)
        self.model.eval()
        
        # Initialize webcam with retry mechanism
        self.cap = None
        self._init_webcam()
        
        # FPS calculation
        self.prev_frame_time = 0
        self.new_frame_time = 0
        self.show_fps = True
        
        # Display settings
        self.show_all_predictions = True  # Show all predictions by default
        self.conf_thresholds = [0.2, 0.4, 0.6]  # Lowered thresholds for better detection
        self.current_threshold = 0  # Start with 20% for better detection
        
        # Colors for visualization
        self.COLORS = {
            'red': (0, 0, 255),     # Human
            'green': (0, 255, 0),   # Animal
            'yellow': (0, 255, 255),# Border/Text
            'white': (255, 255, 255), 
            'black': (0, 0, 0)
        }
        
        # Class-specific colors
        self.class_colors = {
            'human': self.COLORS['red'],
            'default': self.COLORS['green']
        }
    
    def _init_webcam(self):
        """Initialize the webcam with the best available resolution."""
        try:
            self.cap = cv2.VideoCapture(0)
            if not self.cap.isOpened():
                raise RuntimeError("Could not open webcam")
                
            # Try to set a reasonable resolution
            self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
            
            # Get the actual resolution
            width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            print(f"Webcam initialized at {width}x{height} resolution")
            
        except Exception as e:
            print(f"Error initializing webcam: {e}")
            if hasattr(self, 'cap') and self.cap.isOpened():
                self.cap.release()
            raise
    
    def _load_model(self, model_path):
        """Load the trained model with the correct architecture."""
        try:
            # First try to load the model directly (if it's a complete model)
            if torch.cuda.is_available():
                model = torch.load(model_path, map_location=self.device)
            else:
                model = torch.load(model_path, map_location=torch.device('cpu'))
                
            # If we get here, it's a complete model
            model = model.to(self.device)
            return model
            
        except (RuntimeError, AttributeError):
            # If that fails, try loading just the state dict
            try:
                # Use ResNet18 as base
                model = models.resnet18(weights=None)
                num_ftrs = model.fc.in_features
                model.fc = nn.Sequential(
                    nn.Dropout(0.5),
                    nn.Linear(num_ftrs, len(self.class_names))
                )
                
                # Load the state dict
                state_dict = torch.load(model_path, map_location=self.device)
                
                # Handle DataParallel if needed
                if all(key.startswith('module.') for key in state_dict.keys()):
                    from collections import OrderedDict
                    new_state_dict = OrderedDict()
                    for k, v in state_dict.items():
                        name = k[7:]  # remove 'module.' prefix
                        new_state_dict[name] = v
                    state_dict = new_state_dict
                
                model.load_state_dict(state_dict)
                model = model.to(self.device)
                return model
                
            except Exception as e:
                print(f"Error loading model: {e}")
                print("Falling back to pretrained ResNet18 with random weights")
                model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)
                num_ftrs = model.fc.in_features
                model.fc = nn.Linear(num_ftrs, len(self.class_names))
                return model.to(self.device).eval()
        return model
    
    def _get_transforms(self):
        """Define the image transformations matching training."""
        return transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),  # Match training size
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                              std=[0.229, 0.224, 0.225])
        ])
    
    def preprocess_image(self, image):
        """Preprocess the image for the model."""
        # Convert BGR to RGB
        image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # Convert to PIL Image
        pil_image = Image.fromarray(image_rgb)
        # Apply transformations
        input_tensor = self._get_transforms()(pil_image)
        # Add batch dimension
        return input_tensor.unsqueeze(0)
    
    def predict(self, image):
        """Make a prediction on a single image with enhanced detection."""
        try:
            # Preprocess the image
            image_tensor = self.preprocess_image(image)
            
            # Make prediction
            with torch.no_grad():
                outputs = self.model(image_tensor.to(self.device))
                probabilities = torch.nn.functional.softmax(outputs[0], dim=0)
                
            # Get all predictions above threshold
            threshold = self.conf_thresholds[self.current_threshold]
            top_probs, top_indices = torch.topk(probabilities, len(self.class_names))
            
            # Filter by threshold and get top 3
            mask = top_probs >= threshold
            top_probs = top_probs[mask]
            top_indices = top_indices[mask]
            
            # If nothing passes threshold, still show top prediction
            if len(top_probs) == 0:
                top_probs = probabilities.topk(1)[0]
                top_indices = probabilities.topk(1)[1]
            
            # Convert to lists and get top 3
            top_probs = top_probs.cpu().numpy()
            top_indices = top_indices.cpu().numpy()
            
            # Get class names and probabilities
            predictions = []
            for i in range(min(3, len(top_indices))):
                class_name = self.class_names[top_indices[i]]
                prob = float(top_probs[i])
                predictions.append((class_name, prob))
                
            return predictions
            
        except Exception as e:
            print(f"Prediction error: {e}")
            return [("Error", 0.0)]
    
    def get_confidence_color(self, confidence):
        """Get color based on confidence level."""
        if confidence > 0.8:  # High confidence
            return self.COLORS['green']
        elif confidence > 0.6:  # Medium confidence
            return self.COLORS['yellow']
        else:  # Low confidence
            return self.COLORS['red']
    
    def draw_predictions(self, frame, predictions):
        """Draw predictions on the frame with improved visualization."""
        if not predictions or predictions[0][0] == "Error":
            # Show error message or no detections
            text = "No detections" if not predictions else "Error in detection"
            cv2.putText(frame, text, (10, 30), 
                      cv2.FONT_HERSHEY_SIMPLEX, 0.8, self.COLORS['red'], 2)
            return frame
            
        # Draw bounding box (full frame for now)
        h, w = frame.shape[:2]
        
        # Get the top prediction for border color
        top_class = predictions[0][0].lower()
        border_color = self.class_colors.get(top_class, self.COLORS['yellow'])
        
        # Draw border
        border_size = 5
        cv2.rectangle(frame, (0, 0), (w-1, h-1), border_color, border_size)
        
        # Draw predictions
        y_offset = 40
        for i, (class_name, prob) in enumerate(predictions):
            if i == 0 or self.show_all_predictions:
                # Choose color based on class
                color = self.class_colors.get(class_name.lower(), self.COLORS['white'])
                
                # Format text with larger font for top prediction
                font_scale = 0.9 if i == 0 else 0.7
                thickness = 2 if i == 0 else 1
                
                # Add confidence bar
                bar_length = int(150 * prob)
                cv2.rectangle(frame, (10, y_offset - 20), 
                            (10 + bar_length, y_offset - 5), color, -1)
                
                # Add class name and percentage
                text = f"{class_name}: {prob:.1%}"
                (text_width, text_height), _ = cv2.getTextSize(
                    text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
                
                # Draw semi-transparent background for text
                overlay = frame.copy()
                cv2.rectangle(overlay, (5, y_offset - 25), 
                            (25 + text_width, y_offset + 5), (0, 0, 0), -1)
                alpha = 0.7  # Transparency factor
                cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
                
                # Draw text
                cv2.putText(frame, text, (10, y_offset), 
                          cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
                
                y_offset += 35 if i == 0 else 30  # More space after top prediction
                
                # Only show top prediction if not in show all mode
                if not self.show_all_predictions:
                    break
                
        return frame
    
    def update_fps(self):
        """Update FPS counter."""
        current_time = time.time()
        self.new_frame_time = current_time
        fps = 1/(self.new_frame_time-self.prev_frame_time)
        self.prev_frame_time = self.new_frame_time
        return f"FPS: {fps:.1f}"
    
    def _try_webcam_resolutions(self):
        """Try different webcam resolutions until one works."""
        resolutions = [
            (1920, 1080),  # Full HD - best quality
            (1280, 720),   # HD
            (1024, 768),   # XGA
            (800, 600),    # SVGA
            (640, 480)     # VGA
        ]
        
        for width, height in resolutions:
            cap = cv2.VideoCapture(0)
            if not cap.isOpened():
                continue
                
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            
            # Verify the resolution was set correctly
            actual_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            actual_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            
            if actual_width > 0 and actual_height > 0:
                print(f"Webcam resolution set to: {actual_width}x{actual_height}")
                return cap
                
            cap.release()
            
        raise RuntimeError("Could not initialize webcam. Please check if it's being used by another application.")
    
    def run(self):
        """Run the webcam classifier with enhanced controls and feedback."""
        try:
            # Try to initialize webcam with different resolutions
            print("Initializing webcam...")
            cap = self._try_webcam_resolutions()
            
            print("\n=== Animal & Human Classifier ===")
            print("Controls:")
            print("  'c' - Toggle confidence threshold (20% -> 40% -> 60%)")
            print("  'f' - Toggle FPS display")
            print("  's' - Toggle between showing all predictions or just top one")
            print("  'q' - Quit")
            print("\nTip: For best results, ensure good lighting and position objects clearly in frame.\n")
            
            # Initial delay to allow camera to adjust
            print("Adjusting camera settings...")
            for _ in range(30):  # Skip some frames for auto-exposure
                cap.read()
            
            print("Ready for detection!")
            
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("Failed to capture frame. Retrying...")
                    time.sleep(1)
                    cap.release()
                    cap = self._try_webcam_resolutions()
                    continue
                
                # Make prediction
                start_time = time.time()
                predictions = self.predict(frame)
                inference_time = (time.time() - start_time) * 1000  # in ms
                
                # Draw predictions
                frame = self.draw_predictions(frame, predictions)
                
                # Show FPS and inference time if enabled
                if self.show_fps:
                    fps_text = self.update_fps()
                    info_text = f"{fps_text} | {inference_time:.1f}ms"
                    
                    # Draw semi-transparent background for text
                    overlay = frame.copy()
                    cv2.rectangle(overlay, (frame.shape[1] - 150, frame.shape[0] - 30), 
                                (frame.shape[1] - 10, frame.shape[0] - 10), (0, 0, 0), -1)
                    alpha = 0.7
                    cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
                    
                    # Draw text
                    cv2.putText(frame, info_text, 
                              (frame.shape[1] - 140, frame.shape[0] - 15),
                              cv2.FONT_HERSHEY_SIMPLEX, 0.5, self.COLORS['white'], 1)
                
                # Show the frame
                cv2.imshow('Animal & Human Classifier', frame)
                
                # Handle key presses
                key = cv2.waitKey(1) & 0xFF
                
                # Toggle confidence threshold
                if key == ord('c'):
                    self.current_threshold = (self.current_threshold + 1) % len(self.conf_thresholds)
                    threshold = int(self.conf_thresholds[self.current_threshold] * 100)
                    print(f"Confidence threshold: {threshold}%")
                
                # Toggle FPS display
                elif key == ord('f'):
                    self.show_fps = not self.show_fps
                    print(f"FPS display: {'ON' if self.show_fps else 'OFF'}")
                
                # Toggle show all predictions
                elif key == ord('s'):
                    self.show_all_predictions = not self.show_all_predictions
                    print(f"Show all predictions: {'ON' if self.show_all_predictions else 'OFF'}")
                
                # Quit
                elif key == ord('q') or key == 27:  # 27 is ESC key
                    print("\nQuitting...")
                    break
        
        except KeyboardInterrupt:
            print("\nStopping...")
        
        except Exception as e:
            print(f"\nError: {str(e)}")
            print("\nTroubleshooting tips:")
            print("1. Make sure your webcam is properly connected")
            print("2. Check if another application is using the webcam")
            print("3. Try unplugging and reconnecting the webcam")
            print("4. Restart your computer if the issue persists")
            print("5. Make sure you have the latest graphics drivers installed\n")
            
        finally:
            # Release resources
            if 'cap' in locals() and cap.isOpened():
                cap.release()
            cv2.destroyAllWindows()
            print("\nWebcam closed")

if __name__ == "__main__":
    # Create and run the classifier
    classifier = WebcamClassifier()
    classifier.run()
