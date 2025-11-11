"""
Improved Facial Expression Classification Training

This enhanced version includes:
- Transfer learning with pre-trained ResNet
- Better data augmentation
- Class balancing
- Label smoothing
- Improved learning rate scheduling
- Better callbacks and monitoring
"""

import os
from typing import Tuple, List, Dict

import numpy as np
import cv2
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as transforms
import torchvision.models as models

# Constants
RANDOM_SEED = 42
DEFAULT_IMG_SIZE = (96, 96)  # Increased from 48x48
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 75  # Increased from 50
DEFAULT_LEARNING_RATE = 0.001
NUM_WORKERS = 4

# Set random seeds
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(RANDOM_SEED)
    torch.cuda.manual_seed_all(RANDOM_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


class FacialExpressionDataset(Dataset):
    """Custom Dataset with support for weighted sampling."""
    
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None):
        self.images = images
        self.labels = labels
        self.transform = transform
    
    def __len__(self) -> int:
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        image = self.images[idx]
        label = self.labels[idx]
        
        if self.transform:
            image = self.transform(image)
        else:
            image = torch.FloatTensor(image).unsqueeze(0)
        
        return image, label


class ImprovedResNet(nn.Module):
    """
    Transfer learning model using pre-trained ResNet18.
    
    Modified for:
    - Grayscale input (1 channel instead of 3)
    - 5 emotion classes output
    - Better dropout regularization
    """
    
    def __init__(self, num_classes: int = 5, pretrained: bool = True):
        super(ImprovedResNet, self).__init__()
        
        # Load pre-trained ResNet18
        self.model = models.resnet18(pretrained=pretrained)
        
        # Modify first conv layer for grayscale (1 channel)
        self.model.conv1 = nn.Conv2d(
            1, 64, kernel_size=7, stride=2, padding=3, bias=False
        )
        
        # Get number of features from last layer
        num_features = self.model.fc.in_features
        
        # Replace classifier with custom head
        self.model.fc = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_features, 256),
            nn.ReLU(),
            nn.BatchNorm1d(256),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class LabelSmoothingLoss(nn.Module):
    """
    Label smoothing loss to prevent overconfidence.
    Helps improve generalization.
    """
    
    def __init__(self, num_classes: int, smoothing: float = 0.1):
        super().__init__()
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.num_classes = num_classes
        
    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred = pred.log_softmax(dim=-1)
        
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.num_classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
        
        return torch.mean(torch.sum(-true_dist * pred, dim=-1))


class ImprovedFacialExpressionClassifier:
    """Enhanced classifier with transfer learning and advanced techniques."""
    
    def __init__(self, data_dir: str = 'data', img_size: Tuple[int, int] = DEFAULT_IMG_SIZE,
                 use_transfer_learning: bool = True):
        self.data_dir = data_dir
        self.img_size = img_size
        self.use_transfer_learning = use_transfer_learning
        
        # Load class names
        self.classes = sorted(os.listdir(data_dir))
        self.num_classes = len(self.classes)
        
        # Set device
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Enhanced Model Configuration:")
        print(f"  Classes: {self.classes}")
        print(f"  Image size: {self.img_size}")
        print(f"  Transfer learning: {self.use_transfer_learning}")
        print(f"  Device: {self.device}")
        if torch.cuda.is_available():
            print(f"  GPU: {torch.cuda.get_device_name(0)}")
        
        # Initialize
        self.model = None
        self.history = {'train_loss': [], 'train_acc': [], 'val_loss': [], 'val_acc': []}
        self.class_weights = None
        
        # Data splits
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
    
    def load_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """Load and preprocess images."""
        print("\n" + "="*50)
        print("Loading data...")
        print("="*50)
        
        images = []
        labels = []
        
        for class_idx, class_name in enumerate(self.classes):
            class_path = os.path.join(self.data_dir, class_name)
            image_files = [
                f for f in os.listdir(class_path) 
                if f.lower().endswith(('.png', '.jpg', '.jpeg'))
            ]
            
            print(f"Loading {len(image_files)} images from {class_name}...")
            
            for img_file in image_files:
                img_path = os.path.join(class_path, img_file)
                try:
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    if img is not None:
                        img = cv2.resize(img, self.img_size)
                        # Apply histogram equalization for better contrast
                        img = cv2.equalizeHist(img)
                        images.append(img)
                        labels.append(class_idx)
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
        
        images = np.array(images, dtype='float32')
        labels = np.array(labels, dtype='int64')
        
        # Normalize
        images = images / 255.0
        images = images.reshape(-1, self.img_size[0], self.img_size[1], 1)
        
        print(f"\nTotal images: {len(images)}")
        print(f"Image shape: {images.shape}")
        
        return images, labels
    
    def prepare_data(self, test_size: float = 0.15, val_size: float = 0.15) -> None:
        """Load and split data with class distribution analysis."""
        print("\n" + "="*50)
        print("Preparing data splits...")
        print("="*50)
        
        X, y = self.load_data()
        
        # Split data
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            X, y, test_size=test_size, random_state=RANDOM_SEED, stratify=y
        )
        
        val_size_adjusted = val_size / (1 - test_size)
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, test_size=val_size_adjusted, 
            random_state=RANDOM_SEED, stratify=y_temp
        )
        
        print(f"\nData splits:")
        print(f"  Train: {self.X_train.shape[0]} samples")
        print(f"  Validation: {self.X_val.shape[0]} samples")
        print(f"  Test: {self.X_test.shape[0]} samples")
        
        # Calculate class weights for balanced training
        unique, counts = np.unique(self.y_train, return_counts=True)
        self.class_weights = 1.0 / torch.tensor(counts, dtype=torch.float32)
        self.class_weights = self.class_weights / self.class_weights.sum() * len(unique)
        
        print("\nClass distribution and weights:")
        for i, class_name in enumerate(self.classes):
            train_count = np.sum(self.y_train == i)
            print(f"  {class_name}: {train_count} samples (weight: {self.class_weights[i]:.3f})")
    
    def build_model(self) -> nn.Module:
        """Build model with optional transfer learning."""
        print("\n" + "="*50)
        print("Building model...")
        print("="*50)
        
        if self.use_transfer_learning:
            print("Using transfer learning with ResNet18")
            self.model = ImprovedResNet(
                num_classes=self.num_classes, 
                pretrained=True
            ).to(self.device)
        else:
            # Use original CNN (import from train_model.py)
            from train_model import CNN
            self.model = CNN(num_classes=self.num_classes).to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"\nModel Statistics:")
        print(f"  Total parameters: {total_params:,}")
        print(f"  Trainable parameters: {trainable_params:,}")
        
        return self.model
    
    def train(self, epochs: int = DEFAULT_EPOCHS, batch_size: int = DEFAULT_BATCH_SIZE,
              use_label_smoothing: bool = True) -> Dict[str, List[float]]:
        """Train with advanced techniques."""
        print("\n" + "="*50)
        print("Training improved model...")
        print("="*50)
        
        # Enhanced data augmentation
        train_transform = transforms.Compose([
            transforms.ToPILImage(),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(15),
            transforms.RandomAffine(
                degrees=0, 
                translate=(0.15, 0.15),
                scale=(0.9, 1.1),
                shear=10
            ),
            transforms.ToTensor(),
            transforms.RandomErasing(p=0.2),
        ])
        
        val_transform = transforms.Compose([transforms.ToTensor()])
        
        # Create datasets
        train_dataset = FacialExpressionDataset(
            self.X_train, self.y_train, transform=train_transform
        )
        val_dataset = FacialExpressionDataset(
            self.X_val, self.y_val, transform=val_transform
        )
        
        # Balanced sampling
        sample_weights = [self.class_weights[label].item() for label in self.y_train]
        sampler = WeightedRandomSampler(
            sample_weights, len(sample_weights), replacement=True
        )
        
        # Data loaders
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            sampler=sampler,
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available()
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=batch_size, 
            shuffle=False,
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available()
        )
        
        # Loss function with optional label smoothing
        if use_label_smoothing:
            criterion = LabelSmoothingLoss(self.num_classes, smoothing=0.1)
            print("Using label smoothing loss")
        else:
            criterion = nn.CrossEntropyLoss(weight=self.class_weights.to(self.device))
            print("Using weighted cross-entropy loss")
        
        # Optimizer with weight decay
        optimizer = optim.AdamW(
            self.model.parameters(), 
            lr=DEFAULT_LEARNING_RATE,
            weight_decay=0.01
        )
        
        # Cosine annealing with warm restarts
        scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            optimizer, T_0=10, T_mult=2, eta_min=1e-7
        )
        
        # Training loop
        best_val_acc = 0.0
        patience = 15  # Increased patience
        patience_counter = 0
        
        for epoch in range(epochs):
            # Training phase
            self.model.train()
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} [Train]')
            for images, labels in train_pbar:
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                optimizer.zero_grad()
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                
                train_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()
                
                train_pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100 * train_correct / train_total:.2f}%'
                })
            
            train_loss = train_loss / len(train_dataset)
            train_acc = train_correct / train_total
            
            # Validation phase
            self.model.eval()
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            with torch.no_grad():
                val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{epochs} [Val]  ')
                for images, labels in val_pbar:
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                    
                    val_loss += loss.item() * images.size(0)
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
                    
                    val_pbar.set_postfix({
                        'loss': f'{loss.item():.4f}',
                        'acc': f'{100 * val_correct / val_total:.2f}%'
                    })
            
            val_loss = val_loss / len(val_dataset)
            val_acc = val_correct / val_total
            
            # Update history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Print summary
            print(f'\nEpoch {epoch+1}/{epochs}:')
            print(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}')
            print(f'  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')
            print(f'  Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')
            
            # Update learning rate
            scheduler.step()
            
            # Save best model
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'improved_model.pth')
                print(f'  ✓ Best model saved with Val Acc: {val_acc:.4f}')
                patience_counter = 0
            else:
                patience_counter += 1
            
            # Early stopping
            if patience_counter >= patience:
                print(f'\nEarly stopping after {epoch+1} epochs')
                break
            
            print('-' * 70)
        
        # Load best weights
        self.model.load_state_dict(torch.load('improved_model.pth'))
        print(f'\nTraining complete! Best Val Acc: {best_val_acc:.4f}')
        
        return self.history
    
    def evaluate(self) -> Tuple[float, np.ndarray]:
        """Evaluate on test set."""
        # Use same evaluation as original
        from train_model import FacialExpressionClassifier
        temp_classifier = FacialExpressionClassifier()
        temp_classifier.model = self.model
        temp_classifier.device = self.device
        temp_classifier.classes = self.classes
        temp_classifier.X_test = self.X_test
        temp_classifier.y_test = self.y_test
        return temp_classifier.evaluate()
    
    def plot_training_history(self) -> None:
        """Plot training curves."""
        from train_model import FacialExpressionClassifier
        temp_classifier = FacialExpressionClassifier()
        temp_classifier.history = self.history
        temp_classifier.plot_training_history()
    
    def plot_confusion_matrix(self, cm: np.ndarray) -> None:
        """Plot confusion matrix."""
        from train_model import FacialExpressionClassifier
        temp_classifier = FacialExpressionClassifier()
        temp_classifier.classes = self.classes
        temp_classifier.plot_confusion_matrix(cm)
    
    def save_model(self, filepath: str = 'improved_facial_expression_model.pth') -> None:
        """Save model with metadata."""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'num_classes': self.num_classes,
            'classes': self.classes,
            'img_size': self.img_size,
            'use_transfer_learning': self.use_transfer_learning
        }
        torch.save(checkpoint, filepath)
        print(f"\nImproved model saved as '{filepath}'")


def main():
    """Main training pipeline for improved model."""
    print("\n" + "="*70)
    print(" "*10 + "IMPROVED FACIAL EXPRESSION CLASSIFIER")
    print("="*70)
    
    # Initialize improved classifier
    classifier = ImprovedFacialExpressionClassifier(
        data_dir='data',
        img_size=DEFAULT_IMG_SIZE,
        use_transfer_learning=True  # Set False to use original CNN
    )
    
    # Prepare data
    classifier.prepare_data(test_size=0.15, val_size=0.15)
    
    # Build model
    classifier.build_model()
    
    # Train
    classifier.train(epochs=DEFAULT_EPOCHS, batch_size=DEFAULT_BATCH_SIZE)
    
    # Evaluate
    test_accuracy, cm = classifier.evaluate()
    
    # Plot results
    classifier.plot_training_history()
    classifier.plot_confusion_matrix(cm)
    
    # Save model
    classifier.save_model()
    
    print("\n" + "="*70)
    print(" "*20 + "TRAINING COMPLETE!")
    print("="*70)
    print(f"\nFinal Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print("\nGenerated files:")
    print("  - improved_facial_expression_model.pth (improved model)")
    print("  - improved_model.pth (best checkpoint)")
    print("  - training_history.png (updated)")
    print("  - confusion_matrix.png (updated)")
    print("\n")


if __name__ == "__main__":
    main()
