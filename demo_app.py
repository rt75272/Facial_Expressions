"""
Interactive Web Demo for Facial Expression Classification

This script creates a user-friendly web interface using Gradio
where users can upload images and get instant predictions.
"""

import os
import numpy as np
import cv2
import torch
import torch.nn as nn
from PIL import Image
import gradio as gr

# Constants
DEFAULT_IMG_SIZE = (48, 48)


class CNN(nn.Module):
    """CNN architecture for facial expression classification."""
    
    def __init__(self, num_classes: int = 5):
        super(CNN, self).__init__()
        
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
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.conv4(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        return x


# Global model variable
model = None
device = None
classes = None
img_size = None


def load_model(model_path: str = 'facial_expression_model.pth'):
    """
    Load the trained model for inference.
    
    Args:
        model_path: Path to the saved model checkpoint
    """
    global model, device, classes, img_size
    
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load checkpoint
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    
    print(f"Loading model from: {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    
    # Extract metadata
    num_classes = checkpoint['num_classes']
    classes = checkpoint['classes']
    img_size = tuple(checkpoint['img_size'])
    
    # Initialize model
    model = CNN(num_classes=num_classes).to(device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Model loaded! Classes: {classes}\n")


def predict_emotion(image):
    """
    Predict facial expression from an uploaded image.
    
    Args:
        image: PIL Image or numpy array from Gradio
        
    Returns:
        Dictionary mapping emotion classes to their probabilities
    """
    if model is None:
        return {"Error": "Model not loaded!"}
    
    try:
        # Convert PIL Image to numpy array if needed
        if isinstance(image, Image.Image):
            image = np.array(image)
        
        # Convert to grayscale if RGB
        if len(image.shape) == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        
        # Resize to model input size
        image = cv2.resize(image, img_size)
        
        # Normalize
        image = image.astype(np.float32) / 255.0
        
        # Convert to tensor and add batch/channel dimensions
        img_tensor = torch.FloatTensor(image).unsqueeze(0).unsqueeze(0).to(device)
        
        # Make prediction
        with torch.no_grad():
            outputs = model(img_tensor)
            probabilities = torch.nn.functional.softmax(outputs, dim=1)
            probabilities = probabilities.cpu().numpy()[0]
        
        # Create result dictionary for Gradio
        result = {cls: float(prob) for cls, prob in zip(classes, probabilities)}
        
        return result
    
    except Exception as e:
        return {"Error": str(e)}


def create_demo():
    """
    Create and launch the Gradio web interface.
    """
    # Load the model
    load_model()
    
    # Create Gradio interface
    demo = gr.Interface(
        fn=predict_emotion,
        inputs=gr.Image(label="Upload Facial Image", type="pil"),
        outputs=gr.Label(label="Emotion Predictions", num_top_classes=5),
        title="🎭 Facial Expression Classifier",
        description="""
        Upload an image of a face to detect the emotion!
        
        This AI model can recognize **5 emotions**:
        - 😠 Angry
        - 😨 Fear
        - 😊 Happy
        - 😢 Sad
        - 😲 Surprise
        
        **Tips for best results:**
        - Use clear, well-lit images
        - Face should be visible and front-facing
        - Avoid heavily filtered or edited images
        """,
        examples=[
            # You can add example image paths here if you have test images
            # ["examples/happy1.jpg"],
            # ["examples/sad1.jpg"],
        ],
        article="""
        ### About This Model
        
        This facial expression classifier is built using a Convolutional Neural Network (CNN) 
        trained on thousands of facial expression images. The model processes images in grayscale 
        and outputs probability scores for each emotion category.
        
        **Model Details:**
        - Architecture: Custom CNN with 4 convolutional blocks
        - Parameters: ~2.5M trainable parameters
        - Input: 48x48 grayscale images
        - Framework: PyTorch with GPU acceleration
        
        **Performance:**
        The model achieves high accuracy on the test set and provides confidence scores 
        for each prediction to help interpret results.
        """,
        theme=gr.themes.Soft(),
        allow_flagging="never"
    )
    
    return demo


if __name__ == "__main__":
    # Create and launch the demo
    demo = create_demo()
    
    # Launch with sharing enabled to create a public link
    # Set share=False if you only want local access
    demo.launch(
        share=True,  # Creates a public link (valid for 72 hours)
        server_name="0.0.0.0",  # Allow external connections
        server_port=7860  # Default Gradio port
    )
