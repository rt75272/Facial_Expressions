# Facial Expression Prediction - User Guide

This guide shows you how to use the trained model to predict emotions in your own images.

## Prerequisites

Make sure you have:
1. Trained the model (run `python train_model.py`)
2. Model file exists: `facial_expression_model.pth`
3. All dependencies installed (run `pip install -r requirements.txt`)

## Quick Start

### Test Your Setup

Run the test script to verify everything is working:
```bash
python test_prediction.py
```

## Method 1: Command-Line Tool (predict.py)

### Single Image Prediction

Predict emotion in one image:
```bash
python predict.py --image path/to/your/image.jpg
```

**Example:**
```bash
python predict.py --image my_photo.jpg
```

**Output:**
- Console output with prediction and confidence
- Displays the image with prediction overlay

### Batch Prediction

Predict emotions for all images in a folder:
```bash
python predict.py --dir path/to/images/
```

**Example:**
```bash
python predict.py --dir test_images/ --output results/
```

**Output:**
- Processes all images in the directory
- Saves visualization for each image in the output folder
- Console shows progress and predictions

### Advanced Options

```bash
# Use a specific model file
python predict.py --image photo.jpg --model best_model.pth

# Custom output directory
python predict.py --dir photos/ --output my_predictions/

# Get help
python predict.py --help
```

## Method 2: Web Interface (demo_app.py)

### Launch the Demo

Start the interactive web application:
```bash
python demo_app.py
```

**What happens:**
1. Server starts on port 7860
2. Opens automatically in your default browser
3. Provides a local URL: `http://localhost:7860`
4. Creates a public shareable URL (valid for 72 hours)

### Using the Web Interface

1. **Upload Image:** Click or drag-and-drop an image
2. **View Prediction:** See the predicted emotion with confidence
3. **Check Probabilities:** View breakdown of all emotion scores
4. **Try Another:** Upload more images to test

### Sharing the Demo

The public URL (e.g., `https://xxxxx.gradio.live`) can be:
- Shared with others to try your model
- Accessed from any device with internet
- Used for presentations or demos

**Note:** The public link expires after 72 hours.

## Tips for Best Results

### Image Requirements

✅ **Good Images:**
- Clear, well-lit facial images
- Front-facing faces
- Visible facial features
- Natural expressions

❌ **Avoid:**
- Heavily filtered or edited images
- Side profiles or obscured faces
- Very low resolution images
- Multiple faces (model expects single face)

### Supported Emotions

The model can detect 5 emotions:
- 😠 **Angry** - Frowning, furrowed brows
- 😨 **Fear** - Wide eyes, raised eyebrows
- 😊 **Happy** - Smiling, raised cheeks
- 😢 **Sad** - Downturned mouth, lowered eyes
- 😲 **Surprise** - Wide eyes and mouth, raised eyebrows

## Understanding Results

### Confidence Score
- **High (>80%):** Very confident prediction
- **Medium (50-80%):** Reasonably confident
- **Low (<50%):** Uncertain, consider image quality

### Probability Distribution
- Shows how the model scored all 5 emotions
- Useful for understanding ambiguous expressions
- Second-highest score can indicate mixed emotions

## Troubleshooting

### Model Not Found
```
Error: Model file not found: facial_expression_model.pth
```
**Solution:** Train the model first using `python train_model.py`

### Import Errors
```
ModuleNotFoundError: No module named 'gradio'
```
**Solution:** Install dependencies: `pip install -r requirements.txt`

### CUDA Out of Memory
```
RuntimeError: CUDA out of memory
```
**Solution:** The prediction scripts use much less memory than training. If this occurs, the model will automatically fall back to CPU.

### Image Load Error
```
Error loading image: [filename]
```
**Solution:** 
- Check file path is correct
- Ensure image format is supported (.jpg, .png, .jpeg, .bmp, .gif)
- Verify image is not corrupted

## Examples

### Example 1: Test with Training Data
```bash
# Pick a random image from the dataset
python predict.py --image data/Happy/some_happy_face.jpg
```

### Example 2: Batch Process Photos
```bash
# Process all your photos
python predict.py --dir ~/Pictures/faces/ --output predictions/
```

### Example 3: Demo for Friends
```bash
# Start web demo and share the public link
python demo_app.py
```

## Integration into Your Projects

You can use the predictor in your own Python code:

```python
from predict import FacialExpressionPredictor

# Load model
predictor = FacialExpressionPredictor('facial_expression_model.pth')

# Make prediction
emotion, confidence, probabilities = predictor.predict('image.jpg')

print(f"Emotion: {emotion}")
print(f"Confidence: {confidence:.2%}")
```

## Performance Notes

- **GPU:** Predictions are very fast (~10ms per image)
- **CPU:** Still fast (~100ms per image)
- **Batch Processing:** Efficient for large numbers of images
- **Web Demo:** Real-time predictions in the browser

## Next Steps

- Try the model on your own photos
- Share the web demo with friends
- Experiment with different types of facial expressions
- Consider fine-tuning on your specific use case

## Need Help?

If you encounter issues:
1. Run `python test_prediction.py` to diagnose problems
2. Check that all files are in the correct location
3. Verify dependencies are installed
4. Ensure the model file is not corrupted

Happy predicting! 🎭
