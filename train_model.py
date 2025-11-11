"""
Facial Expression Classification using Deep Learning

This module implements a CNN-based facial expression classifier using PyTorch.
It supports 5 emotion classes: Angry, Fear, Happy, Sad, and Surprise.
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
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

# Constants
RANDOM_SEED = 42
DEFAULT_IMG_SIZE = (48, 48)
DEFAULT_BATCH_SIZE = 32
DEFAULT_EPOCHS = 50
DEFAULT_LEARNING_RATE = 0.001
NUM_WORKERS = 4

# Set random seeds for reproducibility
np.random.seed(RANDOM_SEED)
torch.manual_seed(RANDOM_SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed(RANDOM_SEED)
    torch.cuda.manual_seed_all(RANDOM_SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class FacialExpressionDataset(Dataset):
    """
    Custom PyTorch Dataset for facial expression images.
    
    This class handles loading and transforming grayscale facial images
    for the emotion classification task.
    
    Args:
        images: NumPy array of shape (N, H, W, 1) containing grayscale images
        labels: NumPy array of shape (N,) containing integer class labels
        transform: Optional torchvision transforms to apply to images
    """
    
    def __init__(self, images: np.ndarray, labels: np.ndarray, transform=None):
        """Initialize dataset with images, labels, and optional transforms."""
        self.images = images
        self.labels = labels
        self.transform = transform
    
    def __len__(self) -> int:
        """Return the total number of samples in the dataset."""
        return len(self.images)
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        """
        Retrieve a single sample from the dataset.
        
        Args:
            idx: Index of the sample to retrieve
            
        Returns:
            Tuple of (image_tensor, label) where image is a PyTorch tensor
        """
        image = self.images[idx]
        label = self.labels[idx]
        
        # Apply transformations if provided, otherwise convert to tensor
        if self.transform:
            image = self.transform(image)
        else:
            image = torch.FloatTensor(image).unsqueeze(0)
        
        return image, label


class CNN(nn.Module):
    """
    Convolutional Neural Network for facial expression classification.
    
    Architecture:
        - 4 convolutional blocks (each with 2 conv layers + batch norm + pooling + dropout)
        - Progressive filter increases: 32 -> 64 -> 128 -> 256
        - 3 fully connected layers with dropout for classification
        
    Args:
        num_classes: Number of emotion classes to predict (default: 5)
    """
    
    def __init__(self, num_classes: int = 5):
        """Initialize the CNN architecture."""
        super(CNN, self).__init__()
        
        # First Convolutional Block (Input: 48x48x1 -> Output: 24x24x32)
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),  # Preserve spatial dimensions
            nn.BatchNorm2d(32),  # Normalize activations
            nn.ReLU(inplace=True),  # Non-linear activation
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # Reduce spatial dimensions by half
            nn.Dropout(0.25)  # Prevent overfitting
        )
        
        # Second Convolutional Block (Input: 24x24x32 -> Output: 12x12x64)
        self.conv2 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25)
        )
        
        # Third Convolutional Block (Input: 12x12x64 -> Output: 6x6x128)
        self.conv3 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25)
        )
        
        # Fourth Convolutional Block (Input: 6x6x128 -> Output: 3x3x256)
        self.conv4 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25)
        )
        
        # Fully Connected Layers (Input: 3x3x256=2304 -> Output: num_classes)
        self.fc = nn.Sequential(
            nn.Linear(256 * 3 * 3, 512),  # First dense layer
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),  # Higher dropout for dense layers
            nn.Linear(512, 256),  # Second dense layer
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)  # Output layer (logits)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through the network.
        
        Args:
            x: Input tensor of shape (batch_size, 1, 48, 48)
            
        Returns:
            Output logits of shape (batch_size, num_classes)
        """
        # Pass through convolutional blocks
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        
        # Flatten for fully connected layers
        x = x.view(x.size(0), -1)
        
        # Pass through fully connected layers
        x = self.fc(x)
        
        return x


class FacialExpressionClassifier:
    """
    Main class for training and evaluating facial expression classification models.
    
    This class handles the complete pipeline: data loading, preprocessing, model building,
    training, evaluation, and saving results.
    
    Args:
        data_dir: Path to directory containing emotion class subdirectories.
        img_size: Tuple of (height, width) for resizing images.
    """
    
    def __init__(self, data_dir: str = 'data', img_size: Tuple[int, int] = DEFAULT_IMG_SIZE):
        """Initialize the classifier with data directory and image size."""
        self.data_dir = data_dir
        self.img_size = img_size
        
        # Load class names from directory structure
        self.classes = sorted(os.listdir(data_dir))
        self.num_classes = len(self.classes)
        
        # Set up device (GPU if available, otherwise CPU)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        # Print configuration
        print(f"Found {self.num_classes} classes: {self.classes}")
        print(f"Using device: {self.device}")
        if torch.cuda.is_available():
            print(f"GPU: {torch.cuda.get_device_name(0)}")
            print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.2f} GB")
        
        # Initialize model and training attributes
        self.model = None
        self.history = {
            'train_loss': [],
            'train_acc': [],
            'val_loss': [],
            'val_acc': []
        }
        
        # Data splits (to be populated by prepare_data)
        self.X_train = None
        self.X_val = None
        self.X_test = None
        self.y_train = None
        self.y_val = None
        self.y_test = None
    
    def load_data(self) -> Tuple[np.ndarray, np.ndarray]:
        """
        Load and preprocess images from the data directory.
        
        This method:
        1. Iterates through class subdirectories.
        2. Loads images in grayscale.
        3. Resizes to target dimensions.
        4. Normalizes pixel values to [0, 1].
        5. Adds channel dimension for CNN input.
        
        Returns:
            Tuple of (images, labels) as NumPy arrays.
        """
        print("\n" + "="*50)
        print("Loading data...")
        print("="*50)
        
        images = []
        labels = []
        
        # Load images from each class directory
        for class_idx, class_name in enumerate(self.classes):
            class_path = os.path.join(self.data_dir, class_name)
            
            # Get all image files in the directory
            image_files = [
                f for f in os.listdir(class_path) 
                if f.lower().endswith(('.png', '.jpg', '.jpeg'))
            ]
            
            print(f"Loading {len(image_files)} images from {class_name}...")
            
            # Process each image
            for img_file in image_files:
                img_path = os.path.join(class_path, img_file)
                try:
                    # Read image in grayscale mode
                    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
                    
                    if img is not None:
                        # Resize to target dimensions
                        img = cv2.resize(img, self.img_size)
                        images.append(img)
                        labels.append(class_idx)
                except Exception as e:
                    print(f"Error loading {img_path}: {e}")
        
        # Convert lists to NumPy arrays
        images = np.array(images, dtype='float32')
        labels = np.array(labels, dtype='int64')
        
        # Normalize pixel values to range [0, 1]
        images = images / 255.0
        
        # Reshape to add channel dimension: (N, H, W) -> (N, H, W, 1)
        images = images.reshape(-1, self.img_size[0], self.img_size[1], 1)
        
        print(f"\nTotal images loaded: {len(images)}")
        print(f"Image shape: {images.shape}")
        print(f"Labels shape: {labels.shape}")
        
        return images, labels
    
    def prepare_data(self, test_size: float = 0.15, val_size: float = 0.15) -> None:
        """
        Load data and split into train, validation, and test sets.
        
        Uses stratified splitting to maintain class distribution across all sets.
        
        Args:
            test_size: Fraction of data to use for testing (default: 0.15)
            val_size: Fraction of data to use for validation (default: 0.15)
        """
        print("\n" + "="*50)
        print("Preparing data splits...")
        print("="*50)
        
        # Load all data
        X, y = self.load_data()
        
        # First split: separate test set (stratified by class)
        X_temp, self.X_test, y_temp, self.y_test = train_test_split(
            X, y, 
            test_size=test_size, 
            random_state=RANDOM_SEED, 
            stratify=y
        )
        
        # Second split: separate train and validation from remaining data
        # Adjust validation size to be relative to remaining data
        val_size_adjusted = val_size / (1 - test_size)
        self.X_train, self.X_val, self.y_train, self.y_val = train_test_split(
            X_temp, y_temp, 
            test_size=val_size_adjusted, 
            random_state=RANDOM_SEED, 
            stratify=y_temp
        )
        
        # Print split sizes
        print(f"\nTrain set: {self.X_train.shape[0]} samples")
        print(f"Validation set: {self.X_val.shape[0]} samples")
        print(f"Test set: {self.X_test.shape[0]} samples")
        
        # Print class distribution across splits
        print("\nClass distribution:")
        for i, class_name in enumerate(self.classes):
            train_count = np.sum(self.y_train == i)
            val_count = np.sum(self.y_val == i)
            test_count = np.sum(self.y_test == i)
            print(f"  {class_name}: Train={train_count}, Val={val_count}, Test={test_count}")
    
    def build_model(self) -> nn.Module:
        """
        Build and initialize the CNN model.
        
        Creates a CNN instance, moves it to the appropriate device (GPU/CPU),
        and prints parameter statistics.
        
        Returns:
            The initialized CNN model
        """
        print("\n" + "="*50)
        print("Building CNN model...")
        print("="*50)
        
        # Create model and move to device
        self.model = CNN(num_classes=self.num_classes).to(self.device)
        
        # Count model parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        
        print(f"\nModel Summary:")
        print(f"Total parameters: {total_params:,}")
        print(f"Trainable parameters: {trainable_params:,}")
        print(f"Model moved to: {self.device}")
        
        return self.model
    
    def train(self, epochs: int = DEFAULT_EPOCHS, batch_size: int = DEFAULT_BATCH_SIZE) -> Dict[str, List[float]]:
        """
        Train the CNN model with data augmentation and early stopping.
        
        This method:
        1. Creates data loaders with augmentation for training
        2. Sets up loss function, optimizer, and learning rate scheduler
        3. Trains for specified epochs with validation
        4. Saves best model based on validation accuracy
        5. Implements early stopping to prevent overfitting
        
        Args:
            epochs: Maximum number of training epochs (default: 50)
            batch_size: Number of samples per batch (default: 32)
            
        Returns:
            Dictionary containing training history (losses and accuracies)
        """
        print("\n" + "="*50)
        print("Training model...")
        print("="*50)
        
        # Define data augmentation for training set
        train_transform = transforms.Compose([
            transforms.ToPILImage(),  # Convert numpy array to PIL Image
            transforms.RandomHorizontalFlip(p=0.5),  # Flip horizontally with 50% probability
            transforms.RandomRotation(10),  # Rotate randomly ±10 degrees
            transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),  # Random translation
            transforms.ToTensor(),  # Convert back to tensor
        ])
        
        # No augmentation for validation (only convert to tensor)
        val_transform = transforms.Compose([
            transforms.ToTensor(),
        ])
        
        # Create datasets with appropriate transforms
        train_dataset = FacialExpressionDataset(
            self.X_train, self.y_train, transform=train_transform
        )
        val_dataset = FacialExpressionDataset(
            self.X_val, self.y_val, transform=val_transform
        )
        
        # Create data loaders for batching and shuffling
        # pin_memory speeds up CPU-to-GPU data transfer
        train_loader = DataLoader(
            train_dataset, 
            batch_size=batch_size, 
            shuffle=True,  # Shuffle training data each epoch
            num_workers=NUM_WORKERS,  # Parallel data loading
            pin_memory=torch.cuda.is_available()  # Optimize GPU transfer
        )
        val_loader = DataLoader(
            val_dataset, 
            batch_size=batch_size, 
            shuffle=False,  # No need to shuffle validation data
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available()
        )
        
        # Set up training components
        criterion = nn.CrossEntropyLoss()  # Loss function for multi-class classification
        optimizer = optim.Adam(self.model.parameters(), lr=DEFAULT_LEARNING_RATE)
        
        # Learning rate scheduler reduces LR when validation loss plateaus
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer, 
            mode='min',  # Minimize validation loss
            factor=0.5,  # Reduce LR by half
            patience=5,  # Wait 5 epochs before reducing
            min_lr=1e-7  # Minimum learning rate
        )
        
        # Early stopping parameters
        best_val_acc = 0.0  # Track best validation accuracy
        patience = 10  # Stop if no improvement for 10 epochs
        patience_counter = 0  # Count epochs without improvement
        
        # Main training loop
        for epoch in range(epochs):
            # ===== TRAINING PHASE =====
            self.model.train()  # Set model to training mode (enables dropout, etc.)
            train_loss = 0.0
            train_correct = 0
            train_total = 0
            
            # Progress bar for training
            train_pbar = tqdm(train_loader, desc=f'Epoch {epoch+1}/{epochs} [Train]')
            
            for images, labels in train_pbar:
                # Move data to device (GPU/CPU)
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                optimizer.zero_grad()  # Clear gradients from previous iteration
                outputs = self.model(images)  # Get model predictions
                loss = criterion(outputs, labels)  # Calculate loss
                
                # Backward pass and optimization
                loss.backward()  # Compute gradients
                optimizer.step()  # Update model weights
                
                # Accumulate statistics
                train_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)  # Get predicted class
                train_total += labels.size(0)
                train_correct += (predicted == labels).sum().item()
                
                # Update progress bar
                train_pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100 * train_correct / train_total:.2f}%'
                })
            
            # Calculate average training metrics
            train_loss = train_loss / len(train_dataset)
            train_acc = train_correct / train_total
            
            # ===== VALIDATION PHASE =====
            self.model.eval()  # Set model to evaluation mode (disables dropout, etc.)
            val_loss = 0.0
            val_correct = 0
            val_total = 0
            
            # No gradient computation needed for validation
            with torch.no_grad():
                val_pbar = tqdm(val_loader, desc=f'Epoch {epoch+1}/{epochs} [Val]  ')
                
                for images, labels in val_pbar:
                    # Move data to device
                    images = images.to(self.device)
                    labels = labels.to(self.device)
                    
                    # Forward pass only (no backprop)
                    outputs = self.model(images)
                    loss = criterion(outputs, labels)
                    
                    # Accumulate validation statistics
                    val_loss += loss.item() * images.size(0)
                    _, predicted = torch.max(outputs.data, 1)
                    val_total += labels.size(0)
                    val_correct += (predicted == labels).sum().item()
                    
                    # Update progress bar
                    val_pbar.set_postfix({
                        'loss': f'{loss.item():.4f}',
                        'acc': f'{100 * val_correct / val_total:.2f}%'
                    })
            
            # Calculate average validation metrics
            val_loss = val_loss / len(val_dataset)
            val_acc = val_correct / val_total
            
            # ===== EPOCH SUMMARY =====
            # Save metrics to history
            self.history['train_loss'].append(train_loss)
            self.history['train_acc'].append(train_acc)
            self.history['val_loss'].append(val_loss)
            self.history['val_acc'].append(val_acc)
            
            # Print epoch summary
            print(f'\nEpoch {epoch+1}/{epochs}:')
            print(f'  Train Loss: {train_loss:.4f}, Train Acc: {train_acc:.4f}')
            print(f'  Val Loss: {val_loss:.4f}, Val Acc: {val_acc:.4f}')
            print(f'  Learning Rate: {optimizer.param_groups[0]["lr"]:.6f}')
            
            # Update learning rate based on validation loss
            scheduler.step(val_loss)
            
            # Save model if validation accuracy improved
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                torch.save(self.model.state_dict(), 'best_model.pth')
                print(f'  ✓ Best model saved with Val Acc: {val_acc:.4f}')
                patience_counter = 0  # Reset patience counter
            else:
                patience_counter += 1  # Increment patience counter
            
            # Check for early stopping
            if patience_counter >= patience:
                print(f'\nEarly stopping triggered after {epoch+1} epochs')
                print(f'No improvement for {patience} consecutive epochs')
                break
            
            print('-' * 70)
        
        # Load the best model weights
        self.model.load_state_dict(torch.load('best_model.pth'))
        print(f'\nTraining complete! Best Val Acc: {best_val_acc:.4f}')
        
        return self.history
    
    def evaluate(self) -> Tuple[float, np.ndarray]:
        """
        Evaluate the trained model on the test set.
        
        Computes test loss, accuracy, per-class metrics, and confusion matrix.
        
        Returns:
            Tuple of (test_accuracy, confusion_matrix)
        """
        print("\n" + "="*50)
        print("Evaluating model on test data...")
        print("="*50)
        
        # Create test dataset (no augmentation)
        test_transform = transforms.Compose([
            transforms.ToTensor(),
        ])
        test_dataset = FacialExpressionDataset(
            self.X_test, self.y_test, transform=test_transform
        )
        test_loader = DataLoader(
            test_dataset, 
            batch_size=DEFAULT_BATCH_SIZE, 
            shuffle=False,  # Keep original order for test set
            num_workers=NUM_WORKERS,
            pin_memory=torch.cuda.is_available()
        )
        
        # Set model to evaluation mode
        self.model.eval()
        test_loss = 0.0
        test_correct = 0
        test_total = 0
        all_predictions = []  # Store all predictions
        all_labels = []  # Store all true labels
        
        criterion = nn.CrossEntropyLoss()
        
        # Evaluate without computing gradients
        with torch.no_grad():
            test_pbar = tqdm(test_loader, desc='Testing')
            
            for images, labels in test_pbar:
                # Move data to device
                images = images.to(self.device)
                labels = labels.to(self.device)
                
                # Forward pass
                outputs = self.model(images)
                loss = criterion(outputs, labels)
                
                # Accumulate metrics
                test_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                test_total += labels.size(0)
                test_correct += (predicted == labels).sum().item()
                
                # Store predictions and labels for detailed analysis
                all_predictions.extend(predicted.cpu().numpy())
                all_labels.extend(labels.cpu().numpy())
                
                # Update progress bar
                test_pbar.set_postfix({
                    'loss': f'{loss.item():.4f}',
                    'acc': f'{100 * test_correct / test_total:.2f}%'
                })
        
        # Calculate final metrics
        test_loss = test_loss / len(test_dataset)
        test_accuracy = test_correct / test_total
        
        print(f"\nTest Loss: {test_loss:.4f}")
        print(f"Test Accuracy: {test_accuracy:.4f}")
        
        # Print detailed classification report (precision, recall, F1-score per class)
        print("\nClassification Report:")
        print(classification_report(
            all_labels, all_predictions, 
            target_names=self.classes
        ))
        
        # Compute confusion matrix
        cm = confusion_matrix(all_labels, all_predictions)
        
        return test_accuracy, cm
    
    def plot_training_history(self) -> None:
        """
        Plot and save training and validation metrics over epochs.
        
        Creates a 2-panel figure showing:
        1. Accuracy curves (train vs validation)
        2. Loss curves (train vs validation)
        """
        if not self.history['train_loss']:
            print("No training history to plot!")
            return
        
        # Create figure with two subplots
        fig, axes = plt.subplots(1, 2, figsize=(15, 5))
        
        epochs_range = range(1, len(self.history['train_loss']) + 1)
        
        # Plot accuracy curves
        axes[0].plot(epochs_range, self.history['train_acc'], 
                    label='Train Accuracy', marker='o', markersize=4)
        axes[0].plot(epochs_range, self.history['val_acc'], 
                    label='Val Accuracy', marker='s', markersize=4)
        axes[0].set_title('Model Accuracy', fontsize=14, fontweight='bold')
        axes[0].set_xlabel('Epoch', fontsize=12)
        axes[0].set_ylabel('Accuracy', fontsize=12)
        axes[0].legend(fontsize=10)
        axes[0].grid(True, alpha=0.3)
        
        # Plot loss curves
        axes[1].plot(epochs_range, self.history['train_loss'], 
                    label='Train Loss', marker='o', markersize=4)
        axes[1].plot(epochs_range, self.history['val_loss'], 
                    label='Val Loss', marker='s', markersize=4)
        axes[1].set_title('Model Loss', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Epoch', fontsize=12)
        axes[1].set_ylabel('Loss', fontsize=12)
        axes[1].legend(fontsize=10)
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('training_history.png', dpi=300, bbox_inches='tight')
        print("\nTraining history plot saved as 'training_history.png'")
        plt.close()
    
    def plot_confusion_matrix(self, cm: np.ndarray) -> None:
        """
        Plot and save the confusion matrix as a heatmap.
        
        Args:
            cm: Confusion matrix from sklearn.metrics.confusion_matrix
        """
        plt.figure(figsize=(10, 8))
        
        # Create heatmap with annotations
        sns.heatmap(
            cm, 
            annot=True,  # Show numbers in cells
            fmt='d',  # Integer format
            cmap='Blues',  # Color scheme
            xticklabels=self.classes,  # Class names on x-axis
            yticklabels=self.classes,  # Class names on y-axis
            cbar_kws={'label': 'Count'}
        )
        
        plt.title('Confusion Matrix', fontsize=16, fontweight='bold', pad=20)
        plt.ylabel('True Label', fontsize=12)
        plt.xlabel('Predicted Label', fontsize=12)
        plt.tight_layout()
        plt.savefig('confusion_matrix.png', dpi=300, bbox_inches='tight')
        print("Confusion matrix plot saved as 'confusion_matrix.png'")
        plt.close()
    
    def save_model(self, filepath: str = 'facial_expression_model.pth') -> None:
        """
        Save the trained model and metadata to disk.
        
        Saves both the model weights and necessary metadata (classes, image size)
        for later loading and inference.
        
        Args:
            filepath: Path where the model checkpoint will be saved
        """
        if self.model is None:
            print("No model to save!")
            return
        
        # Create checkpoint with model weights and metadata
        checkpoint = {
            'model_state_dict': self.model.state_dict(),  # Model weights
            'num_classes': self.num_classes,  # Number of emotion classes
            'classes': self.classes,  # Class names in order
            'img_size': self.img_size  # Expected input image size
        }
        torch.save(checkpoint, filepath)
        print(f"\nModel saved as '{filepath}'")
        
        # Save class names to separate text file for easy reference
        with open('class_names.txt', 'w') as f:
            for class_name in self.classes:
                f.write(f"{class_name}\n")
        print("Class names saved as 'class_names.txt'")


def main() -> None:
    """
    Main training pipeline for facial expression classification.
    
    This function orchestrates the complete workflow:
    1. Initialize classifier
    2. Load and split data
    3. Build CNN model
    4. Train with validation
    5. Evaluate on test set
    6. Generate visualizations
    7. Save model and results
    """
    # Print header
    print("\n" + "="*70)
    print(" "*15 + "FACIAL EXPRESSION CLASSIFIER")
    print("="*70)
    
    # Initialize classifier with data directory and image size
    classifier = FacialExpressionClassifier(
        data_dir='data', 
        img_size=DEFAULT_IMG_SIZE
    )
    
    # Load data and create train/validation/test splits
    classifier.prepare_data(test_size=0.15, val_size=0.15)
    
    # Build the CNN model architecture
    classifier.build_model()
    
    # Train the model with data augmentation and early stopping
    classifier.train(epochs=DEFAULT_EPOCHS, batch_size=DEFAULT_BATCH_SIZE)
    
    # Evaluate the trained model on test set
    test_accuracy, cm = classifier.evaluate()
    
    # Generate visualization plots
    classifier.plot_training_history()
    classifier.plot_confusion_matrix(cm)
    
    # Save the final trained model
    classifier.save_model('facial_expression_model.pth')
    
    # Print summary
    print("\n" + "="*70)
    print(" "*20 + "TRAINING COMPLETE!")
    print("="*70)
    print(f"\nFinal Test Accuracy: {test_accuracy:.4f} ({test_accuracy*100:.2f}%)")
    print("\nGenerated files:")
    print("  - facial_expression_model.pth (trained model with metadata)")
    print("  - best_model.pth (best checkpoint during training)")
    print("  - class_names.txt (emotion class labels)")
    print("  - training_history.png (accuracy and loss curves)")
    print("  - confusion_matrix.png (classification performance heatmap)")
    print("\n")


if __name__ == "__main__":
    main()
