# Model Improvement Strategies

Based on your current model and dataset, here are proven strategies to improve prediction accuracy:

## 🎯 Immediate Improvements (Quick Wins)

### 1. **Data Augmentation Enhancement**
**Current:** Basic flips and rotations
**Improvement:** Add more sophisticated augmentations

```python
# Enhanced augmentation in train_model.py
train_transform = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomHorizontalFlip(p=0.5),
    transforms.RandomRotation(15),  # Increase from 10
    transforms.RandomAffine(
        degrees=0, 
        translate=(0.15, 0.15),  # More translation
        scale=(0.9, 1.1),  # Add scaling
        shear=10  # Add shearing
    ),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),  # Add brightness/contrast
    transforms.RandomErasing(p=0.2),  # Randomly erase parts
    transforms.ToTensor(),
])
```

### 2. **Training Hyperparameters**
**Current Issues to Address:**

**A. Learning Rate Optimization**
```python
# Use cosine annealing instead of ReduceLROnPlateau
scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
    optimizer, 
    T_0=10,  # Restart every 10 epochs
    T_mult=2,
    eta_min=1e-7
)
```

**B. Optimizer Improvements**
```python
# Try AdamW with weight decay
optimizer = optim.AdamW(
    model.parameters(), 
    lr=0.001,
    weight_decay=0.01  # L2 regularization
)
```

### 3. **Model Architecture Enhancements**

**A. Add Residual Connections (ResNet-style)**
```python
class ImprovedCNN(nn.Module):
    # Add skip connections between blocks
    def forward(self, x):
        x1 = self.conv1(x)
        x2 = self.conv2(x1) + x1  # Skip connection
        # ... continue with residual connections
```

**B. Add Attention Mechanism**
```python
class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction),
            nn.ReLU(),
            nn.Linear(channels // reduction, channels),
            nn.Sigmoid()
        )
    
    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)
```

### 4. **Use Pre-trained Models (Transfer Learning)**
This often gives the biggest improvement!

```python
import torchvision.models as models

# Use pre-trained ResNet or EfficientNet
model = models.resnet18(pretrained=True)
# Modify first layer for grayscale
model.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
# Modify last layer for 5 classes
model.fc = nn.Linear(model.fc.in_features, 5)
```

### 5. **Class Imbalance Handling**
Your dataset has imbalanced classes (Happy: 18,439 vs others).

**A. Weighted Loss**
```python
# Calculate class weights
class_counts = [7104, 6812, 12907, 8787, 5759]  # From your data
class_weights = 1.0 / torch.tensor(class_counts, dtype=torch.float)
class_weights = class_weights / class_weights.sum() * len(class_weights)

# Use weighted loss
criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))
```

**B. Balanced Sampling**
```python
from torch.utils.data import WeightedRandomSampler

# Create balanced sampler
sample_weights = [class_weights[label] for label in y_train]
sampler = WeightedRandomSampler(sample_weights, len(sample_weights))

train_loader = DataLoader(
    train_dataset,
    batch_size=batch_size,
    sampler=sampler,  # Use balanced sampler
    num_workers=4
)
```

## 🚀 Advanced Improvements

### 6. **Ensemble Methods**
Train multiple models and average predictions:

```python
# Train 3-5 models with different seeds
models = [train_model(seed=i) for i in range(5)]

# Ensemble prediction
def ensemble_predict(image):
    predictions = []
    for model in models:
        pred = model(image)
        predictions.append(pred)
    return torch.stack(predictions).mean(dim=0)
```

### 7. **Mixup / CutMix Augmentation**
```python
def mixup_data(x, y, alpha=0.2):
    lam = np.random.beta(alpha, alpha)
    batch_size = x.size()[0]
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam

# In training loop
mixed_x, y_a, y_b, lam = mixup_data(images, labels)
outputs = model(mixed_x)
loss = lam * criterion(outputs, y_a) + (1 - lam) * criterion(outputs, y_b)
```

### 8. **Label Smoothing**
Prevents overconfidence:

```python
class LabelSmoothingLoss(nn.Module):
    def __init__(self, classes, smoothing=0.1):
        super().__init__()
        self.confidence = 1.0 - smoothing
        self.smoothing = smoothing
        self.classes = classes
        
    def forward(self, pred, target):
        pred = pred.log_softmax(dim=-1)
        with torch.no_grad():
            true_dist = torch.zeros_like(pred)
            true_dist.fill_(self.smoothing / (self.classes - 1))
            true_dist.scatter_(1, target.unsqueeze(1), self.confidence)
        return torch.mean(torch.sum(-true_dist * pred, dim=-1))
```

### 9. **Test-Time Augmentation (TTA)**
```python
def predict_with_tta(model, image, num_augments=5):
    predictions = []
    
    # Original
    predictions.append(model(image))
    
    # Augmented versions
    for _ in range(num_augments):
        aug_image = augment(image)  # Apply random augmentation
        predictions.append(model(aug_image))
    
    return torch.stack(predictions).mean(dim=0)
```

### 10. **Larger Input Size**
Current: 48x48 → Try 96x96 or 128x128

```python
# More detail captured with larger images
classifier = FacialExpressionClassifier(
    data_dir='data', 
    img_size=(96, 96)  # Increase from 48x48
)
```

## 📊 Data-Focused Improvements

### 11. **Data Cleaning**
- Remove mislabeled images
- Remove duplicates
- Filter low-quality images

```python
# Remove images with low confidence predictions
# These might be mislabeled
def find_suspicious_samples(model, dataset, threshold=0.3):
    suspicious = []
    for i, (img, label) in enumerate(dataset):
        pred = model(img)
        confidence = pred.max()
        if confidence < threshold:
            suspicious.append(i)
    return suspicious
```

### 12. **Data Collection**
- Add more training data (especially for underrepresented classes)
- Use external datasets (FER2013, AffectNet, RAF-DB)
- Consider synthetic data generation (GANs)

### 13. **Better Preprocessing**
```python
# Face detection + alignment
import cv2

face_cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')

def preprocess_face(image):
    # Detect face
    faces = face_cascade.detectMultiScale(image, 1.3, 5)
    if len(faces) > 0:
        x, y, w, h = faces[0]
        face = image[y:y+h, x:x+w]
        # Apply histogram equalization
        face = cv2.equalizeHist(face)
        return face
    return image
```

## 🎓 Training Strategy Improvements

### 14. **Longer Training with Better Monitoring**
```python
# Train for more epochs
epochs = 100  # Instead of 50

# Better early stopping
early_stopping = EarlyStopping(
    patience=15,  # Increase from 10
    min_delta=0.001,  # Only stop if improvement is meaningful
    restore_best_weights=True
)
```

### 15. **Learning Rate Finder**
```python
def find_lr(model, train_loader, init_lr=1e-7, final_lr=10):
    optimizer = optim.Adam(model.parameters(), lr=init_lr)
    lr_scheduler = optim.lr_scheduler.ExponentialLR(optimizer, gamma=1.1)
    
    lrs, losses = [], []
    for images, labels in train_loader:
        optimizer.zero_grad()
        outputs = model(images.to(device))
        loss = criterion(outputs, labels.to(device))
        loss.backward()
        optimizer.step()
        
        lrs.append(optimizer.param_groups[0]['lr'])
        losses.append(loss.item())
        lr_scheduler.step()
        
        if optimizer.param_groups[0]['lr'] > final_lr:
            break
    
    # Plot and find best LR
    plt.plot(lrs, losses)
    plt.xscale('log')
    plt.show()
```

### 16. **Gradual Unfreezing (Transfer Learning)**
```python
# Freeze pre-trained layers initially
for param in model.parameters():
    param.requires_grad = False
model.fc.requires_grad = True

# Train classifier only for 5 epochs
train(model, epochs=5)

# Unfreeze all and train with lower LR
for param in model.parameters():
    param.requires_grad = True
optimizer = optim.Adam(model.parameters(), lr=1e-4)
train(model, epochs=20)
```

## 📈 Expected Improvements

| Strategy | Expected Gain | Difficulty | Time |
|----------|--------------|------------|------|
| Better augmentation | +2-5% | Easy | 10 min |
| Class balancing | +3-7% | Easy | 15 min |
| Transfer learning | +5-15% | Medium | 30 min |
| Ensemble (5 models) | +3-8% | Medium | Long |
| Larger input size | +2-4% | Easy | Retrain |
| Label smoothing | +1-3% | Easy | 10 min |
| Better preprocessing | +2-5% | Hard | 1-2 hrs |
| TTA | +1-2% | Easy | 5 min |

## 🎯 Recommended Priority

**Start with these (in order):**

1. ✅ **Transfer Learning** - Biggest impact, relatively easy
2. ✅ **Class Balancing** - Quick fix for imbalanced data
3. ✅ **Enhanced Augmentation** - Simple code change
4. ✅ **Better Optimizer** (AdamW) - One line change
5. ✅ **Larger Input Size** (96x96) - If you have GPU memory

## 🔧 Quick Wins to Try Now

I'll create an improved training script with these optimizations!

Would you like me to:
1. Create an improved training script with these enhancements?
2. Implement transfer learning with ResNet/EfficientNet?
3. Add ensemble prediction support?
4. Create a data cleaning/analysis tool?

Let me know which improvements you'd like me to implement first!
