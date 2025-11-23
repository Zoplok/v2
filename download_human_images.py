import os
import requests
from PIL import Image
from io import BytesIO

# Create directories if they don't exist
os.makedirs('combined_dataset/train/human', exist_ok=True)
os.makedirs('combined_dataset/val/human', exist_ok=True)
os.makedirs('combined_dataset/test/human', exist_ok=True)

# Sample image URLs (free-to-use images)
image_urls = [
    'https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=300',
    'https://images.unsplash.com/photo-1500648767791-00dcc994a43e?w=300',
    'https://images.unsplash.com/photo-1534528741775-53994a69daeb?w=300',
    'https://images.unsplash.com/photo-1519085360753-af0119f7cbe7?w=300',
    'https://images.unsplash.com/photo-1494790108377-be9c29b29330?w=300',
    'https://images.unsplash.com/photo-1560250097-0b93528c311a?w=300',
    'https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=300',
    'https://images.unsplash.com/photo-1500648767791-00dcc994a43e?w=300',
    'https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=300',
    'https://images.unsplash.com/photo-1500648767791-00dcc994a43e?w=300',
    'https://images.unsplash.com/photo-1534528741775-53994a69daeb?w=300',
    'https://images.unsplash.com/photo-1519085360753-af0119f7cbe7?w=300',
    'https://images.unsplash.com/photo-1494790108377-be9c29b29330?w=300',
    'https://images.unsplash.com/photo-1560250097-0b93528c311a?w=300',
    'https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=300',
    'https://images.unsplash.com/photo-1500648767791-00dcc994a43e?w=300',
    'https://images.unsplash.com/photo-1534528741775-53994a69daeb?w=300',
    'https://images.unsplash.com/photo-1519085360753-af0119f7cbe7?w=300',
    'https://images.unsplash.com/photo-1494790108377-be9c29b29330?w=300',
    'https://images.unsplash.com/photo-1560250097-0b93528c311a?w=300',
    'https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=300',
    'https://images.unsplash.com/photo-1500648767791-00dcc994a43e?w=300',
    'https://images.unsplash.com/photo-1534528741775-53994a69daeb?w=300',
    'https://images.unsplash.com/photo-1519085360753-af0119f7cbe7?w=300',
    'https://images.unsplash.com/photo-1494790108377-be9c29b29330?w=300',
    'https://images.unsplash.com/photo-1560250097-0b93528c311a?w=300',
    'https://images.unsplash.com/photo-1507003211169-0a1dd7228f2d?w=300',
    'https://images.unsplash.com/photo-1500648767791-00dcc994a43e?w=300',
    'https://images.unsplash.com/photo-1534528741775-53994a69daeb?w=300',
    'https://images.unsplash.com/photo-1519085360753-af0119f7cbe7?w=300',
]

print("Downloading sample human images...")
for i, url in enumerate(image_urls):
    try:
        response = requests.get(url, stream=True)
        img = Image.open(BytesIO(response.content))
        
        # Save to appropriate split (train/val/test)
        if i < 20:  # First 20 images for training
            img_path = f'combined_dataset/train/human/human_{i}.jpg'
        elif i < 25:  # Next 5 for validation
            img_path = f'combined_dataset/val/human/human_{i}.jpg'
        else:  # Last 5 for testing
            img_path = f'combined_dataset/test/human/human_{i}.jpg'
            
        img.save(img_path)
        print(f"Saved {img_path}")
        
    except Exception as e:
        print(f"Error downloading image {i}: {e}")

print("\nNext steps:")
print("1. Copy your animal images to combined_dataset/train/animal, etc.")
print("2. Run the training script with the updated dataset")
