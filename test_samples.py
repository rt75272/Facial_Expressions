"""
Batch Test Script - Test the model on sample images from each emotion class
"""

import os
import random
from predict import FacialExpressionPredictor

def test_samples():
    """Test the model on random samples from each emotion class."""
    
    # Initialize predictor
    print("="*70)
    print(" "*20 + "TESTING MODEL PREDICTIONS")
    print("="*70)
    
    try:
        predictor = FacialExpressionPredictor('facial_expression_model.pth')
    except Exception as e:
        print(f"Error loading model: {e}")
        return
    
    # Get sample images from each class
    data_dir = 'data'
    if not os.path.exists(data_dir):
        print(f"Error: Data directory not found: {data_dir}")
        return
    
    print("\nTesting on sample images from each emotion class...\n")
    
    # Test each emotion class
    results = []
    for emotion_class in predictor.classes:
        class_dir = os.path.join(data_dir, emotion_class)
        
        if not os.path.exists(class_dir):
            print(f"Warning: Directory not found: {class_dir}")
            continue
        
        # Get all images in the class directory
        images = [
            f for f in os.listdir(class_dir) 
            if f.lower().endswith(('.png', '.jpg', '.jpeg'))
        ]
        
        if not images:
            print(f"Warning: No images found in {class_dir}")
            continue
        
        # Pick a random image
        sample_image = random.choice(images)
        image_path = os.path.join(class_dir, sample_image)
        
        # Make prediction
        try:
            predicted, confidence, _ = predictor.predict(image_path)
            is_correct = predicted == emotion_class
            
            results.append({
                'true_class': emotion_class,
                'predicted': predicted,
                'confidence': confidence,
                'correct': is_correct,
                'filename': sample_image
            })
            
            # Print result
            status = "✓" if is_correct else "✗"
            print(f"{status} True: {emotion_class:10s} | Predicted: {predicted:10s} | "
                  f"Confidence: {confidence:6.2%} | {sample_image}")
            
        except Exception as e:
            print(f"Error processing {image_path}: {e}")
    
    # Print summary
    if results:
        correct = sum(1 for r in results if r['correct'])
        total = len(results)
        accuracy = correct / total if total > 0 else 0
        
        print("\n" + "="*70)
        print(f"Sample Test Results: {correct}/{total} correct ({accuracy:.1%})")
        print("="*70)
        
        # Show confusion
        print("\nNote: This is just a quick test on random samples.")
        print("For comprehensive evaluation, see the confusion matrix from training.")
    else:
        print("\nNo results to display.")


if __name__ == "__main__":
    test_samples()
