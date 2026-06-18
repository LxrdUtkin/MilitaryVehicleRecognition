"""
Hierarchical Tank Classification Training Script

Trains two levels of models:
- Level 1: Classifies 5 main tank types (T64, T72, T80, Leopard2, Abrams)
- Level 2: Classifies modifications for each main tank type
"""

import os
import numpy as np
import json
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split
from torchvision import transforms, datasets
from torchvision.models import resnet50, ResNet50_Weights
from sklearn.metrics import classification_report, confusion_matrix

# Configuration
HIERARCHICAL_DATA_DIR = 'hierarchical_dataset'
MODEL_DIR = 'model'
LEVEL1_MODEL_PATH = os.path.join(MODEL_DIR, 'level1_main_tanks.pth')
LEVEL2_MODEL_DIR = os.path.join(MODEL_DIR, 'level2')

MAIN_TANKS = ['T64', 'T72', 'T80', 'Leopard2', 'Abrams']

IMG_SIZE = (224, 224)
BATCH_SIZE = 16
EPOCHS = 120
LEARNING_RATE = 0.0001
WEIGHT_DECAY = 5e-4
LABEL_SMOOTHING = 0.1

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Set random seeds
np.random.seed(42)
torch.manual_seed(42)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(42)
torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


class TankResNet(nn.Module):
    """Transfer Learning Model using ResNet50"""
    def __init__(self, num_classes, pretrained=True):
        super(TankResNet, self).__init__()
        
        if pretrained:
            self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        else:
            self.backbone = resnet50(weights=None)
        
        # Freeze early layers
        for param in list(self.backbone.parameters())[:-20]:
            param.requires_grad = False
        
        num_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(0.6),
            nn.Linear(num_features, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        return self.backbone(x)


def get_transforms(is_train=True):
    """Get data transforms"""
    if is_train:
        return transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.RandomCrop(IMG_SIZE),
            transforms.RandomRotation(30),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.1),
            transforms.RandomAffine(degrees=15, translate=(0.2, 0.2), shear=15, scale=(0.8, 1.2)),
            transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.1),
            transforms.RandomGrayscale(p=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            transforms.RandomErasing(p=0.2, scale=(0.02, 0.33))
        ])
    else:
        return transforms.Compose([
            transforms.Resize(IMG_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0
    
    for images, labels in train_loader:
        images, labels = images.to(device), labels.to(device)
        
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()
        
        running_loss += loss.item()
        _, predicted = torch.max(outputs.data, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(train_loader)
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """Validate model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0
    
    with torch.no_grad():
        for images, labels in val_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    
    epoch_loss = running_loss / len(val_loader)
    epoch_acc = correct / total
    return epoch_loss, epoch_acc


def train_model(train_dir, val_dir, num_classes, model_path, class_indices_path, model_name="Model"):
    """Train a single model"""
    print(f"\n{'='*60}")
    print(f"Training {model_name}")
    print(f"{'='*60}")
    
    # Create data loaders
    train_transform = get_transforms(is_train=True)
    val_transform = get_transforms(is_train=False)
    
    train_dataset = datasets.ImageFolder(root=train_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=val_dir, transform=val_transform)
    
    class_indices = train_dataset.class_to_idx
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0, drop_last=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=0)
    
    print(f"Number of classes: {num_classes}")
    print(f"Training samples: {len(train_dataset)}")
    print(f"Validation samples: {len(val_dataset)}")
    
    # Create model
    model = TankResNet(num_classes=num_classes, pretrained=True).to(device)
    
    # Loss and optimizer
    criterion = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING) if LABEL_SMOOTHING > 0 else nn.CrossEntropyLoss()
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(optimizer, T_0=15, T_mult=2, eta_min=1e-7)
    
    # Training loop
    history = {'loss': [], 'val_loss': [], 'accuracy': [], 'val_accuracy': []}
    best_val_acc = 0.0
    patience_counter = 0
    patience = 25
    min_improvement = 0.001
    
    for epoch in range(EPOCHS):
        # Gradual unfreezing
        if epoch == 15:
            print("\n🔓 Unfreezing more layers (epoch 15)...")
            for param in list(model.backbone.parameters())[:-50]:
                param.requires_grad = True
        elif epoch == 30:
            print("\n🔓 Unfreezing even more layers (epoch 30)...")
            for param in list(model.backbone.parameters())[:-30]:
                param.requires_grad = True
        elif epoch == 50:
            print("\n🔓 Unfreezing most layers (epoch 50)...")
            for param in list(model.backbone.parameters())[:-10]:
                param.requires_grad = True
        
        train_loss, train_acc = train_epoch(model, train_loader, criterion, optimizer, device)
        val_loss, val_acc = validate(model, val_loader, criterion, device)
        
        history['loss'].append(train_loss)
        history['val_loss'].append(val_loss)
        history['accuracy'].append(train_acc)
        history['val_accuracy'].append(val_acc)
        
        scheduler.step()
        current_lr = optimizer.param_groups[0]['lr']
        
        print(f'Epoch [{epoch+1}/{EPOCHS}]')
        print(f'Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f} ({train_acc*100:.2f}%)')
        print(f'Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f} ({val_acc*100:.2f}%)')
        print(f'Learning Rate: {current_lr:.6f}')
        
        # Save best model
        if val_acc > best_val_acc + min_improvement:
            improvement = val_acc - best_val_acc
            best_val_acc = val_acc
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'val_acc': val_acc,
                'train_acc': train_acc,
                'class_indices': class_indices
            }, model_path)
            print(f'✓ Model saved! (Val Acc: {val_acc:.4f} = {val_acc*100:.2f}%, Improvement: +{improvement:.4f})')
            patience_counter = 0
        else:
            patience_counter += 1
            if val_acc > best_val_acc:
                best_val_acc = val_acc
        
        if patience_counter >= patience and best_val_acc < 0.3:
            print(f'⚠ Early stopping at epoch {epoch+1}')
            break
        
        print('-' * 50)
    
    # Save class indices
    with open(class_indices_path, 'w') as f:
        json.dump(class_indices, f, indent=2)
    
    # Load best model
    checkpoint = torch.load(model_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    
    print(f"\n{'='*60}")
    print(f"Training Complete for {model_name}!")
    print(f"{'='*60}")
    print(f"Best validation accuracy: {checkpoint['val_acc']:.4f} ({checkpoint['val_acc']*100:.2f}%)")
    print(f"{'='*60}\n")
    
    return model, class_indices


def train_level1():
    """Train Level 1 model: Main tank classification"""
    train_dir = os.path.join(HIERARCHICAL_DATA_DIR, 'train', 'level1')
    val_dir = os.path.join(HIERARCHICAL_DATA_DIR, 'val', 'level1')
    
    num_classes = len(MAIN_TANKS)
    class_indices_path = os.path.join(MODEL_DIR, 'level1_class_indices.json')
    
    os.makedirs(MODEL_DIR, exist_ok=True)
    
    model, class_indices = train_model(
        train_dir=train_dir,
        val_dir=val_dir,
        num_classes=num_classes,
        model_path=LEVEL1_MODEL_PATH,
        class_indices_path=class_indices_path,
        model_name="Level 1 (Main Tanks)"
    )
    
    return model, class_indices


def train_level2():
    """Train Level 2 models: Modification classification for each main tank"""
    os.makedirs(LEVEL2_MODEL_DIR, exist_ok=True)
    
    level2_models = {}
    
    for main_tank in MAIN_TANKS:
        train_dir = os.path.join(HIERARCHICAL_DATA_DIR, 'train', 'level2', main_tank)
        val_dir = os.path.join(HIERARCHICAL_DATA_DIR, 'val', 'level2', main_tank)
        
        if not os.path.exists(train_dir):
            print(f"⚠ Warning: No data found for {main_tank} modifications")
            continue
        
        # Get modifications (subdirectories)
        modifications = [d for d in os.listdir(train_dir) 
                        if os.path.isdir(os.path.join(train_dir, d))]
        
        if len(modifications) < 2:
            print(f"⚠ Warning: {main_tank} has less than 2 modifications, skipping")
            continue
        
        num_classes = len(modifications)
        model_path = os.path.join(LEVEL2_MODEL_DIR, f'{main_tank}_modifications.pth')
        class_indices_path = os.path.join(LEVEL2_MODEL_DIR, f'{main_tank}_class_indices.json')
        
        print(f"\n{'='*60}")
        print(f"Training Level 2 model for {main_tank}")
        print(f"Modifications: {', '.join(modifications)}")
        print(f"{'='*60}")
        
        model, class_indices = train_model(
            train_dir=train_dir,
            val_dir=val_dir,
            num_classes=num_classes,
            model_path=model_path,
            class_indices_path=class_indices_path,
            model_name=f"Level 2 ({main_tank} Modifications)"
        )
        
        level2_models[main_tank] = {
            'model': model,
            'class_indices': class_indices,
            'modifications': modifications
        }
    
    return level2_models


def main():
    """Main training function"""
    print("=" * 60)
    print("Hierarchical Tank Classification Training")
    print("=" * 60)
    
    # Check if hierarchical dataset exists
    if not os.path.exists(HIERARCHICAL_DATA_DIR):
        print(f"Error: Hierarchical dataset not found: {HIERARCHICAL_DATA_DIR}")
        print("Please run: python prepare_hierarchical_dataset.py")
        return
    
    # Train Level 1 model
    print("\n" + "=" * 60)
    print("STEP 1: Training Level 1 Model (Main Tanks)")
    print("=" * 60)
    level1_model, level1_class_indices = train_level1()
    
    # Train Level 2 models
    print("\n" + "=" * 60)
    print("STEP 2: Training Level 2 Models (Modifications)")
    print("=" * 60)
    level2_models = train_level2()
    
    print("\n" + "=" * 60)
    print("All models trained successfully!")
    print("=" * 60)
    print(f"Level 1 model: {LEVEL1_MODEL_PATH}")
    print(f"Level 2 models: {LEVEL2_MODEL_DIR}")
    print(f"Trained {len(level2_models)} Level 2 models")


if __name__ == "__main__":
    main()

