import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim import lr_scheduler
import torchvision
from torchvision import datasets, models, transforms
import time
import os
import copy
from pathlib import Path

def train_model(data_dir, model_name='resnet18', num_epochs=25, batch_size=4, lr=0.001):
    # Enhanced data augmentation for training
    data_transforms = {
        'train': transforms.Compose([
            transforms.RandomResizedCrop(224, scale=(0.8, 1.0)),
            transforms.RandomRotation(15),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2, hue=0.1),
            transforms.RandomAffine(0, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2)
        ]),
        'val': transforms.Compose([
            transforms.Resize(256),
            transforms.CenterCrop(224),
            transforms.ToTensor(),
            transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
        ]),
    }

    # Create data loaders
    image_datasets = {
        x: datasets.ImageFolder(os.path.join(data_dir, x), data_transforms[x])
        for x in ['train', 'val']
    }
    
    dataloaders = {
        x: torch.utils.data.DataLoader(
            image_datasets[x], 
            batch_size=batch_size,
            shuffle=True, 
            num_workers=4
        )
        for x in ['train', 'val']
    }
    
    dataset_sizes = {x: len(image_datasets[x]) for x in ['train', 'val']}
    class_names = image_datasets['train'].classes
    num_classes = len(class_names)
    
    print(f"Dataset sizes: {dataset_sizes}")
    print(f"Classes: {class_names}")
    
    # Use GPU if available
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Calculate class weights for imbalanced dataset
    from collections import Counter
    import numpy as np
    
    # Get class distribution
    train_targets = [s[1] for s in image_datasets['train'].samples]
    class_counts = Counter(train_targets)
    class_weights = {cls: 1.0 / count for cls, count in class_counts.items()}
    sample_weights = [class_weights[cls] for cls in train_targets]
    
    # Create weighted sampler
    from torch.utils.data import WeightedRandomSampler
    sampler = WeightedRandomSampler(
        weights=sample_weights,
        num_samples=len(sample_weights),
        replacement=True
    )
    
    # Update dataloaders to use the sampler
    dataloaders['train'] = torch.utils.data.DataLoader(
        image_datasets['train'],
        batch_size=batch_size,
        sampler=sampler,  # Use the weighted sampler
        num_workers=4
    )
    
    # Load pre-trained model with more capacity
    if model_name == 'resnet50':
        model_ft = models.resnet50(weights='ResNet50_Weights.IMAGENET1K_V1')
        num_ftrs = model_ft.fc.in_features
        model_ft.fc = nn.Sequential(
            nn.Dropout(0.5),  # Add dropout for regularization
            nn.Linear(num_ftrs, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes)
        )
    elif model_name == 'resnet18':
        model_ft = models.resnet18(weights='ResNet18_Weights.IMAGENET1K_V1')
        num_ftrs = model_ft.fc.in_features
        model_ft.fc = nn.Sequential(
            nn.Dropout(0.5),  # Add dropout for regularization
            nn.Linear(num_ftrs, num_classes)
        )
    else:
        raise ValueError(f"Model {model_name} not supported")
    
    model_ft = model_ft.to(device)
    
    # Loss function with class weights
    class_weights_tensor = torch.FloatTensor(list(class_weights.values())).to(device)
    criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    
    # Optimizer with weight decay for regularization
    optimizer_ft = optim.AdamW(model_ft.parameters(), lr=lr, weight_decay=1e-4)
    
    # Learning rate scheduler with warmup
    from torch.optim.lr_scheduler import OneCycleLR
    
    # Total training steps
    total_steps = len(dataloaders['train']) * num_epochs
    
    # One cycle learning rate scheduler
    scheduler = OneCycleLR(
        optimizer_ft,
        max_lr=lr,
        total_steps=total_steps,
        pct_start=0.1,  # Warmup for 10% of training
        anneal_strategy='cos',
        cycle_momentum=True,
        base_momentum=0.85,
        max_momentum=0.95
    )
    
    # Learning rate scheduler
    exp_lr_scheduler = lr_scheduler.StepLR(optimizer_ft, step_size=7, gamma=0.1)
    
    # Train the model
    model_ft = train_model_impl(
        model_ft, criterion, optimizer_ft, exp_lr_scheduler,
        dataloaders, dataset_sizes, device, num_epochs=num_epochs
    )
    
    # Save the model
    save_dir = Path('saved_models')
    save_dir.mkdir(exist_ok=True)
    model_path = save_dir / 'animal_classifier.pth'
    torch.save(model_ft.state_dict(), model_path)
    print(f"Model saved to {model_path}")
    
    return model_ft, class_names

def train_model_impl(model, criterion, optimizer, scheduler, dataloaders, dataset_sizes, device, num_epochs=25):
    since = time.time()
    best_model_wts = copy.deepcopy(model.state_dict())
    best_acc = 0.0

    for epoch in range(num_epochs):
        print(f'Epoch {epoch}/{num_epochs - 1}')
        print('-' * 10)

        # Each epoch has a training and validation phase
        for phase in ['train', 'val']:
            if phase == 'train':
                model.train()  # Set model to training mode
            else:
                model.eval()   # Set model to evaluate mode

            running_loss = 0.0
            running_corrects = 0

            # Iterate over data
            for inputs, labels in dataloaders[phase]:
                inputs = inputs.to(device)
                labels = labels.to(device)

                # Zero the parameter gradients
                optimizer.zero_grad()

                # Forward pass
                with torch.set_grad_enabled(phase == 'train'):
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    loss = criterion(outputs, labels)

                    # Backward + optimize only if in training phase
                    if phase == 'train':
                        loss.backward()
                        optimizer.step()

                # Statistics
                running_loss += loss.item() * inputs.size(0)
                running_corrects += torch.sum(preds == labels.data)
            
            if phase == 'train':
                scheduler.step()

            epoch_loss = running_loss / dataset_sizes[phase]
            epoch_acc = running_corrects.double() / dataset_sizes[phase]

            print(f'{phase} Loss: {epoch_loss:.4f} Acc: {epoch_acc:.4f}')

            # Deep copy the model if it's the best so far
            if phase == 'val' and epoch_acc > best_acc:
                best_acc = epoch_acc
                best_model_wts = copy.deepcopy(model.state_dict())

        print()

    time_elapsed = time.time() - since
    print(f'Training complete in {time_elapsed // 60:.0f}m {time_elapsed % 60:.0f}s')
    print(f'Best val Acc: {best_acc:4f}')

    # Load best model weights
    model.load_state_dict(best_model_wts)
    return model

if __name__ == "__main__":
    data_dir = 'classification_dataset'
    model, class_names = train_model(data_dir, num_epochs=10, batch_size=4)
    print("Training completed!")
    print(f"Classes learned: {class_names}")
