import os
import json
import numpy as np
import torch
import torch.nn as nn
from torchvision import transforms
from torchvision.models import resnet50, ResNet50_Weights
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from PIL import Image


class TankResNet(nn.Module):
    """Transfer Learning Model using ResNet50"""
    def __init__(self, num_classes=7, pretrained=True):
        super(TankResNet, self).__init__()
        
        if pretrained:
            self.backbone = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
        else:
            self.backbone = resnet50(weights=None)
        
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


class TankEfficientNet(nn.Module):
    """Transfer Learning Model using EfficientNet-B0"""
    def __init__(self, num_classes=7, pretrained=True):
        super(TankEfficientNet, self).__init__()
        
        if pretrained:
            self.backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        else:
            self.backbone = efficientnet_b0(weights=None)
        
        num_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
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


class TankCNN(nn.Module):
    """CNN model for tank classification"""
    def __init__(self, num_classes=7):
        super(TankCNN, self).__init__()
        
        # First convolutional block
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25)
        )
        
        # Second convolutional block
        self.conv2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25)
        )
        
        # Third convolutional block
        self.conv3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25)
        )
        
        # Fourth convolutional block
        self.conv4 = nn.Sequential(
            nn.Conv2d(256, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(512, 512, kernel_size=3, padding=1),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2, 2),
            nn.Dropout2d(0.25)
        )
        
        # Global Average Pooling
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        
        # Enhanced classifier
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, 1024),
            nn.LayerNorm(1024),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(1024, 512),
            nn.LayerNorm(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = self.avgpool(x)
        x = self.classifier(x)
        return x


class HierarchicalTankPredictor:
    """Class for hierarchical prediction of tank types from images"""
    
    def __init__(self, 
                 level1_model_path='model/level1_main_tanks.pth',
                 level1_efficientnet_model_path='model/level1_main_tanks_efficientnet.pth',
                 level1_class_indices_path='model/level1_class_indices.json',
                 level2_model_dir='model/level2',
                 level2_efficientnet_model_dir='model/level2_efficientnet'):
        self.level1_model_path = level1_model_path
        self.level1_efficientnet_model_path = level1_efficientnet_model_path
        self.level1_class_indices_path = level1_class_indices_path
        self.level2_model_dir = level2_model_dir
        self.level2_efficientnet_model_dir = level2_efficientnet_model_dir
        
        self.level1_model = None
        self.level1_efficientnet_model = None
        self.level1_class_indices = None
        self.level1_class_names = None
        
        self.level2_models = {}
        self.level2_efficientnet_models = {}
        self.level2_class_indices = {}
        
        self.img_size = (224, 224)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        self.main_tanks = ['T64', 'T72', 'T80', 'Leopard2', 'Abrams']
        
        self._load_level1_model()
        self._load_level1_efficientnet_model()
        self._load_level2_models()
        self._load_level2_efficientnet_models()
    
    def _load_level1_model(self):
        """Load the Level 1 ResNet50 model (main tanks)"""
        if not os.path.exists(self.level1_model_path):
            raise FileNotFoundError(f"Level 1 ResNet50 model file not found: {self.level1_model_path}")
        
        print(f"Loading Level 1 ResNet50 model from {self.level1_model_path}...")
        checkpoint = torch.load(self.level1_model_path, map_location=self.device, weights_only=False)
        
        num_classes = len(checkpoint.get('class_indices', {}))
        if num_classes == 0:
            num_classes = len(self.main_tanks)
            print(f"⚠ Could not determine number of classes, using default: {num_classes}")
        else:
            print(f"Detected {num_classes} classes from checkpoint")
        
        self.level1_model = TankResNet(num_classes=num_classes, pretrained=False)
        self.level1_model.load_state_dict(checkpoint['model_state_dict'])
        self.level1_model.to(self.device)
        self.level1_model.eval()
        print("Level 1 ResNet50 model loaded successfully!")
        
        # Load class indices
        if os.path.exists(self.level1_class_indices_path):
            with open(self.level1_class_indices_path, 'r') as f:
                self.level1_class_indices = json.load(f)
            self.level1_class_names = {v: k for k, v in self.level1_class_indices.items()}
            print(f"Loaded {len(self.level1_class_names)} main tank classes: {list(self.level1_class_indices.keys())}")
    
    def _load_level1_efficientnet_model(self):
        """Load the Level 1 EfficientNet model (main tanks)"""
        if not os.path.exists(self.level1_efficientnet_model_path):
            print(f"⚠ Warning: Level 1 EfficientNet model file not found: {self.level1_efficientnet_model_path}")
            print("   EfficientNet predictions will not be available")
            return
        
        print(f"Loading Level 1 EfficientNet model from {self.level1_efficientnet_model_path}...")
        checkpoint = torch.load(self.level1_efficientnet_model_path, map_location=self.device, weights_only=False)
        
        num_classes = len(checkpoint.get('class_indices', {}))
        if num_classes == 0:
            num_classes = len(self.main_tanks)
        
        self.level1_efficientnet_model = TankEfficientNet(num_classes=num_classes, pretrained=False)
        self.level1_efficientnet_model.load_state_dict(checkpoint['model_state_dict'])
        self.level1_efficientnet_model.to(self.device)
        self.level1_efficientnet_model.eval()
        print("Level 1 EfficientNet model loaded successfully!")
    
    def _load_level2_models(self):
        """Load all Level 2 ResNet50 models (modifications)"""
        if not os.path.exists(self.level2_model_dir):
            print(f"⚠ Warning: Level 2 ResNet50 models directory not found: {self.level2_model_dir}")
            return
        
        print(f"\nLoading Level 2 ResNet50 models from {self.level2_model_dir}...")
        
        for main_tank in self.main_tanks:
            model_path = os.path.join(self.level2_model_dir, f'{main_tank}_modifications.pth')
            class_indices_path = os.path.join(self.level2_model_dir, f'{main_tank}_class_indices.json')
            
            if not os.path.exists(model_path):
                print(f"⚠ Level 2 ResNet50 model not found for {main_tank}")
                continue
            
            # Load model
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            num_classes = len(checkpoint.get('class_indices', {}))
            
            if num_classes == 0:
                continue
            
            model = TankResNet(num_classes=num_classes, pretrained=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(self.device)
            model.eval()
            
            # Load class indices
            class_indices = {}
            if os.path.exists(class_indices_path):
                with open(class_indices_path, 'r') as f:
                    class_indices = json.load(f)
            
            self.level2_models[main_tank] = {
                'model': model,
                'class_indices': class_indices,
                'class_names': {v: k for k, v in class_indices.items()}
            }
            
            print(f"  ✓ Loaded {main_tank} ResNet50 modifications model ({num_classes} classes)")
        
        print(f"Loaded {len(self.level2_models)} Level 2 ResNet50 models")
    
    def _load_level2_efficientnet_models(self):
        """Load all Level 2 EfficientNet models (modifications)"""
        if not os.path.exists(self.level2_efficientnet_model_dir):
            print(f"⚠ Warning: Level 2 EfficientNet models directory not found: {self.level2_efficientnet_model_dir}")
            print("   EfficientNet Level 2 predictions will not be available")
            return
        
        print(f"\nLoading Level 2 EfficientNet models from {self.level2_efficientnet_model_dir}...")
        
        for main_tank in self.main_tanks:
            model_path = os.path.join(self.level2_efficientnet_model_dir, f'{main_tank}_modifications.pth')
            class_indices_path = os.path.join(self.level2_efficientnet_model_dir, f'{main_tank}_class_indices.json')
            
            if not os.path.exists(model_path):
                print(f"⚠ Level 2 EfficientNet model not found for {main_tank}")
                continue
            
            # Load model
            checkpoint = torch.load(model_path, map_location=self.device, weights_only=False)
            num_classes = len(checkpoint.get('class_indices', {}))
            
            if num_classes == 0:
                continue
            
            model = TankEfficientNet(num_classes=num_classes, pretrained=False)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.to(self.device)
            model.eval()
            
            # Load class indices
            class_indices = {}
            if os.path.exists(class_indices_path):
                with open(class_indices_path, 'r') as f:
                    class_indices = json.load(f)
            
            self.level2_efficientnet_models[main_tank] = {
                'model': model,
                'class_indices': class_indices,
                'class_names': {v: k for k, v in class_indices.items()}
            }
            
            print(f"  ✓ Loaded {main_tank} EfficientNet modifications model ({num_classes} classes)")
        
        print(f"Loaded {len(self.level2_efficientnet_models)} Level 2 EfficientNet models")
    
    def preprocess_image(self, image_path):
        """
        Preprocess an image for prediction.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Preprocessed image tensor
        """
        if not os.path.exists(image_path):
            raise FileNotFoundError(f"Image file not found: {image_path}")
        
        transform = transforms.Compose([
            transforms.Resize(self.img_size),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        img = Image.open(image_path).convert('RGB')
        img_tensor = transform(img).unsqueeze(0)
        
        return img_tensor
    
    def predict_tank(self, image_path):
        """
        Predict tank type and modification from an image using hierarchical classification.
        Returns predictions from both ResNet50 and EfficientNet models.
        
        Args:
            image_path: Path to the image file
            
        Returns:
            Dictionary with prediction results from both models:
            {
                "resnet50": {
                    "main_tank": str,
                    "main_tank_confidence": float,
                    "modification": str,
                    "modification_confidence": float,
                    "full_prediction": str,
                    "level1_probabilities": dict,
                    "level2_probabilities": dict
                },
                "efficientnet": {
                    "main_tank": str,
                    "main_tank_confidence": float,
                    "modification": str,
                    "modification_confidence": float,
                    "full_prediction": str,
                    "level1_probabilities": dict,
                    "level2_probabilities": dict
                }
            }
        """
        # Preprocess image
        img_tensor = self.preprocess_image(image_path)
        img_tensor = img_tensor.to(self.device)
        
        results = {}
        
        # ========== ResNet50 Predictions ==========
        resnet_result = self._predict_with_model(
            img_tensor, 
            self.level1_model, 
            self.level2_models,
            "ResNet50"
        )
        results["resnet50"] = resnet_result
        
        # ========== EfficientNet Predictions ==========
        if self.level1_efficientnet_model is not None:
            efficientnet_result = self._predict_with_model(
                img_tensor,
                self.level1_efficientnet_model,
                self.level2_efficientnet_models,
                "EfficientNet"
            )
            results["efficientnet"] = efficientnet_result
        else:
            results["efficientnet"] = None
        
        return results
    
    def _predict_with_model(self, img_tensor, level1_model, level2_models_dict, model_name):
        """Helper method to predict with a specific model"""
        # Level 1: Predict main tank
        with torch.no_grad():
            level1_outputs = level1_model(img_tensor)
            level1_probs = torch.nn.functional.softmax(level1_outputs[0], dim=0)
            main_tank_idx = torch.argmax(level1_probs).item()
            main_tank_confidence = float(level1_probs[main_tank_idx].item())
            main_tank = self.level1_class_names[main_tank_idx]
        
        # Get Level 1 probabilities
        level1_probabilities = {}
        for idx, prob in enumerate(level1_probs.cpu().numpy()):
            class_name = self.level1_class_names[idx]
            level1_probabilities[class_name] = float(prob)
        
        # Level 2: Predict modification for the main tank
        modification = None
        modification_confidence = 0.0
        level2_probabilities = {}
        
        if main_tank in level2_models_dict:
            level2_model = level2_models_dict[main_tank]['model']
            level2_class_names = level2_models_dict[main_tank]['class_names']
            
            with torch.no_grad():
                level2_outputs = level2_model(img_tensor)
                level2_probs = torch.nn.functional.softmax(level2_outputs[0], dim=0)
                mod_idx = torch.argmax(level2_probs).item()
                modification_confidence = float(level2_probs[mod_idx].item())
                modification = level2_class_names[mod_idx]
            
            # Get Level 2 probabilities
            for idx, prob in enumerate(level2_probs.cpu().numpy()):
                class_name = level2_class_names[idx]
                level2_probabilities[class_name] = float(prob)
        else:
            modification = "Unknown"
            if model_name:
                print(f"⚠ Warning: No Level 2 {model_name} model found for {main_tank}")
        
        # Format full prediction
        if modification and modification != "Unknown":
            full_prediction = f"{main_tank} {modification}"
        else:
            full_prediction = main_tank
        
        return {
            "main_tank": main_tank,
            "main_tank_confidence": main_tank_confidence,
            "modification": modification,
            "modification_confidence": modification_confidence,
            "full_prediction": full_prediction,
            "overall_confidence": main_tank_confidence * modification_confidence if modification_confidence > 0 else main_tank_confidence,
            "level1_probabilities": level1_probabilities,
            "level2_probabilities": level2_probabilities
        }
    
    def _format_class_name(self, class_name):
        """Format class name for display (e.g., Leopard2 -> Leopard 2)"""
        # Add space before numbers
        import re
        formatted = re.sub(r'([a-z])([0-9])', r'\1 \2', class_name, flags=re.IGNORECASE)
        # Capitalize first letter
        formatted = formatted.capitalize()
        return formatted


def predict_tank(image_path, 
                level1_model_path='model/level1_main_tanks.pth',
                level1_efficientnet_model_path='model/level1_main_tanks_efficientnet.pth',
                level1_class_indices_path='model/level1_class_indices.json',
                level2_model_dir='model/level2',
                level2_efficientnet_model_dir='model/level2_efficientnet'):
    """
    Convenience function for hierarchical tank prediction.
    
    Args:
        image_path: Path to the image file
        level1_model_path: Path to Level 1 ResNet50 model
        level1_efficientnet_model_path: Path to Level 1 EfficientNet model
        level1_class_indices_path: Path to Level 1 class indices
        level2_model_dir: Directory with Level 2 ResNet50 models
        level2_efficientnet_model_dir: Directory with Level 2 EfficientNet models
        
    Returns:
        Dictionary with hierarchical prediction results from both models
    """
    predictor = HierarchicalTankPredictor(
        level1_model_path=level1_model_path,
        level1_efficientnet_model_path=level1_efficientnet_model_path,
        level1_class_indices_path=level1_class_indices_path,
        level2_model_dir=level2_model_dir,
        level2_efficientnet_model_dir=level2_efficientnet_model_dir
    )
    return predictor.predict_tank(image_path)


if __name__ == "__main__":
    # Example usage
    import sys
    
    if len(sys.argv) < 2:
        print("Usage: python predict.py <image_path>")
        sys.exit(1)
    
    image_path = sys.argv[1]
    
    try:
        results = predict_tank(image_path)
        print(f"\n{'='*60}")
        print(f"Hierarchical Prediction Results")
        print(f"{'='*60}")
        
        # ResNet50 Results
        if 'resnet50' in results and results['resnet50']:
            resnet = results['resnet50']
            print(f"\n{'='*60}")
            print(f"ResNet50 Results")
            print(f"{'='*60}")
            print(f"\nFull Prediction: {resnet['full_prediction']}")
            print(f"Overall Confidence: {resnet['overall_confidence']:.2%}")
            print(f"\nLevel 1 (Main Tank):")
            print(f"  Main Tank: {resnet['main_tank']}")
            print(f"  Confidence: {resnet['main_tank_confidence']:.2%}")
            print(f"\nLevel 2 (Modification):")
            print(f"  Modification: {resnet['modification']}")
            print(f"  Confidence: {resnet['modification_confidence']:.2%}")
        
        # EfficientNet Results
        if 'efficientnet' in results and results['efficientnet']:
            efficientnet = results['efficientnet']
            print(f"\n{'='*60}")
            print(f"EfficientNet Results")
            print(f"{'='*60}")
            print(f"\nFull Prediction: {efficientnet['full_prediction']}")
            print(f"Overall Confidence: {efficientnet['overall_confidence']:.2%}")
            print(f"\nLevel 1 (Main Tank):")
            print(f"  Main Tank: {efficientnet['main_tank']}")
            print(f"  Confidence: {efficientnet['main_tank_confidence']:.2%}")
            print(f"\nLevel 2 (Modification):")
            print(f"  Modification: {efficientnet['modification']}")
            print(f"  Confidence: {efficientnet['modification_confidence']:.2%}")
        
        print(f"\n{'='*60}")
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
