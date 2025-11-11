"""
Facial Expression Prediction Demo

This script loads a trained model and performs inference on user-provided images.
It can process single images or entire directories of images.
"""

import os
import argparse
from typing import List, Tuple

import numpy as np
import cv2
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
from PIL import Image

# Constants
DEFAULT_IMG_SIZE = (48, 48)


class CNN(nn.Module):
    """
    Convolutional Neural Network for facial expression classification.
    
    This should match the architecture used during training.
    """
    
    def __init__(self, num_classes: int = 5):
        """Initialize the CNN architecture."""
        super(CNN, self).__init__()
        
        # First Convolutional Block (Input: 48x48x1 -> Output: 24x24x32)
        self.conv1 = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(0.25)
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
            nn.Linear(256 * 3 * 3, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(512, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(256, num_classes)
        )
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through the network."""
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


class FacialExpressionPredictor:
    """
    Class for loading a trained model and making predictions on new images.
    
    This class handles:
    - Loading the trained model checkpoint
    - Preprocessing input images
    - Making predictions
    - Visualizing results
    """
    
    def __init__(self, model_path: str = 'facial_expression_model.pth'):
        """
        Initialize the predictor by loading the trained model.
        
        Args:
            model_path: Path to the saved model checkpoint
        """
        # Set device (GPU if available, otherwise CPU)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Load model checkpoint
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        print(f"Loading model from: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Extract metadata from checkpoint
        self.num_classes = checkpoint['num_classes']
        self.classes = checkpoint['classes']
        self.img_size = tuple(checkpoint['img_size'])
        
        print(f"Model classes: {self.classes}")
        print(f"Expected image size: {self.img_size}")
        
        # Initialize and load model
        self.model = CNN(num_classes=self.num_classes).to(self.device)
        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.model.eval()  # Set to evaluation mode
        
        print("Model loaded successfully!\n")
    
    def preprocess_image(self, image_path: str) -> torch.Tensor:
        """
        Preprocess an image for model input.
        
        Steps:
        1. Load image
        2. Convert to grayscale
        3. Resize to model input size
        4. Normalize pixel values
        5. Convert to PyTorch tensor
        
        Args:
            image_path: Path to the input image
            
        Returns:
            Preprocessed image tensor ready for model input
        """
        # Read image in grayscale
        img = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)
        
        if img is None:
            raise ValueError(f"Failed to load image: {image_path}")
        
        # Resize to expected dimensions
        img = cv2.resize(img, self.img_size)
        
        # Normalize pixel values to [0, 1]
        img = img.astype(np.float32) / 255.0
        
        # Convert to PyTorch tensor and add batch and channel dimensions
        # Shape: (H, W) -> (1, 1, H, W)
        img_tensor = torch.FloatTensor(img).unsqueeze(0).unsqueeze(0)
        
        return img_tensor
    
    def predict(self, image_path: str) -> Tuple[str, float, np.ndarray]:
        """
        Predict the facial expression in an image.
        
        Args:
            image_path: Path to the input image
            
        Returns:
            Tuple of (predicted_class, confidence, all_probabilities)
        """
        # Preprocess image
        img_tensor = self.preprocess_image(image_path).to(self.device)
        
        # Make prediction (no gradient computation needed)
        with torch.no_grad():
            outputs = self.model(img_tensor)
            
            # Apply softmax to get probabilities
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            probabilities = probabilities.cpu().numpy()[0]
            
            # Get predicted class
            predicted_idx = np.argmax(probabilities)
            predicted_class = self.classes[predicted_idx]
            confidence = probabilities[predicted_idx]
        
        return predicted_class, confidence, probabilities
    
    def predict_and_display(self, image_path: str, save_path: str = None) -> None:
        """
        Predict expression and display result with visualization.
        
        Args:
            image_path: Path to the input image
            save_path: Optional path to save the visualization
        """
        # Make prediction
        predicted_class, confidence, probabilities = self.predict(image_path)
        
        # Load original image for display
        img = cv2.imread(image_path)
        if img is not None:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        else:
            print(f"Warning: Could not load image for display: {image_path}")
            img = np.zeros((100, 100, 3), dtype=np.uint8)
        
        # Create visualization
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4))
        
        # Display original image
        ax1.imshow(img)
        ax1.axis('off')
        ax1.set_title(f'Predicted: {predicted_class}\nConfidence: {confidence:.2%}', 
                     fontsize=14, fontweight='bold')
        
        # Display probability distribution
        colors = ['red' if i == np.argmax(probabilities) else 'skyblue' 
                 for i in range(len(self.classes))]
        bars = ax2.barh(self.classes, probabilities, color=colors)
        ax2.set_xlabel('Probability', fontsize=12)
        ax2.set_title('Emotion Probabilities', fontsize=14, fontweight='bold')
        ax2.set_xlim(0, 1)
        
        # Add percentage labels on bars
        for bar, prob in zip(bars, probabilities):
            width = bar.get_width()
            ax2.text(width + 0.02, bar.get_y() + bar.get_height()/2, 
                    f'{prob:.1%}', ha='left', va='center', fontsize=10)
        
        plt.tight_layout()
        
        # Save or show
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"Visualization saved to: {save_path}")
        else:
            plt.show()
        
        plt.close()
        
        # Print results
        print(f"\nImage: {os.path.basename(image_path)}")
        print(f"Predicted Emotion: {predicted_class}")
        print(f"Confidence: {confidence:.2%}")
        print("\nAll Probabilities:")
        for cls, prob in zip(self.classes, probabilities):
            print(f"  {cls}: {prob:.2%}")
        print("-" * 50)
    
    def predict_batch(self, image_paths: List[str], output_dir: str = 'predictions') -> None:
        """
        Predict expressions for multiple images.
        
        Args:
            image_paths: List of paths to input images
            output_dir: Directory to save prediction visualizations
        """
        # Create output directory if it doesn't exist
        os.makedirs(output_dir, exist_ok=True)
        
        print(f"\nProcessing {len(image_paths)} images...")
        print("=" * 50)
        
        # Process each image
        for i, img_path in enumerate(image_paths, 1):
            print(f"\n[{i}/{len(image_paths)}] Processing: {os.path.basename(img_path)}")
            
            try:
                # Generate output filename
                base_name = os.path.splitext(os.path.basename(img_path))[0]
                save_path = os.path.join(output_dir, f"{base_name}_prediction.png")
                
                # Predict and save visualization
                self.predict_and_display(img_path, save_path=save_path)
                
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
        
        print(f"\n{'='*50}")
        print(f"All predictions saved to: {output_dir}")


def main():
    """
    Main function to run the facial expression prediction demo.
    
    Supports:
    - Single image prediction
    - Batch prediction on directory
    - Command-line arguments for flexibility
    """
    # Set up command-line argument parser
    parser = argparse.ArgumentParser(
        description='Predict facial expressions from images',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Predict on a single image
  python predict.py --image path/to/image.jpg
  
  # Predict on all images in a directory
  python predict.py --dir path/to/images/
  
  # Use a custom model
  python predict.py --image test.jpg --model my_model.pth
        """
    )
    
    parser.add_argument('--image', type=str, help='Path to a single image file')
    parser.add_argument('--dir', type=str, help='Path to directory containing images')
    parser.add_argument('--model', type=str, default='facial_expression_model.pth',
                       help='Path to trained model (default: facial_expression_model.pth)')
    parser.add_argument('--output', type=str, default='predictions',
                       help='Output directory for predictions (default: predictions)')
    
    args = parser.parse_args()
    
    # Validate arguments
    if not args.image and not args.dir:
        parser.error("Please provide either --image or --dir")
    
    # Initialize predictor
    try:
        predictor = FacialExpressionPredictor(model_path=args.model)
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Process single image
    if args.image:
        if not os.path.exists(args.image):
            print(f"Error: Image file not found: {args.image}")
            return
        
        print(f"Processing single image: {args.image}\n")
        predictor.predict_and_display(args.image)
    
    # Process directory of images
    elif args.dir:
        if not os.path.isdir(args.dir):
            print(f"Error: Directory not found: {args.dir}")
            return
        
        # Get all image files in directory
        image_extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
        image_paths = [
            os.path.join(args.dir, f) 
            for f in os.listdir(args.dir) 
            if f.lower().endswith(image_extensions)
        ]
        
        if not image_paths:
            print(f"No image files found in: {args.dir}")
            return
        
        # Process all images
        predictor.predict_batch(image_paths, output_dir=args.output)


if __name__ == "__main__":
    main()
