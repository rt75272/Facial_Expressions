"""
Quick test script to verify the prediction system works.
"""

import os
import sys

# Test if model file exists
model_path = 'facial_expression_model.pth'
if not os.path.exists(model_path):
    print(f"❌ Model file not found: {model_path}")
    print("Please train the model first using: python train_model.py")
    sys.exit(1)

print(f"✓ Model file found: {model_path}")

# Test imports
try:
    import torch
    import cv2
    import numpy as np
    from PIL import Image
    print("✓ All required packages are installed")
except ImportError as e:
    print(f"❌ Missing package: {e}")
    sys.exit(1)

# Test loading the model
try:
    from predict import FacialExpressionPredictor
    predictor = FacialExpressionPredictor(model_path)
    print(f"✓ Model loaded successfully")
    print(f"  - Classes: {predictor.classes}")
    print(f"  - Image size: {predictor.img_size}")
    print(f"  - Device: {predictor.device}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    sys.exit(1)

print("\n" + "="*50)
print("✓ All tests passed!")
print("="*50)
print("\nYou can now use the prediction tools:")
print("  1. Command-line: python predict.py --image your_image.jpg")
print("  2. Web demo: python demo_app.py")
print()
