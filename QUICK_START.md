# 🚀 Quick Start Guide - IP102 Pest Classification

## Get Started in 5 Minutes!

### Step 1: Install (2 minutes)
```bash
# Double-click or run:
install.bat
```

### Step 2: Verify (1 minute)
```bash
python test_setup.py
```
✓ All checks should pass!

### Step 3: Train (2-4 hours)
```bash
python run.py --full
```

### Step 4: Results
Check: `D:\Thesis-I\Dataset\results\`

---

## 📁 File Guide

### Core Training Files
- **`train.py`** - Main training script
- **`evaluate.py`** - Model evaluation
- **`model.py`** - EfficientNetV2 architecture
- **`dataset.py`** - Data loading & augmentation
- **`utils.py`** - Helper functions

### Configuration
- **`config.py`** - Hyperparameters (edit here!)
- **`requirements.txt`** - Dependencies

### Utilities
- **`run.py`** - One-click execution
- **`test_setup.py`** - System verification
- **`install.bat`** - Automated setup

### Documentation
- **`README.md`** - Full documentation
- **`SETUP_GUIDE.md`** - Detailed setup
- **`QUICK_START.md`** - This file!

---

## ⚙️ Key Configuration (in `config.py`)

```python
MODEL_NAME = 'tf_efficientnetv2_s'  # Best for pest classification
BATCH_SIZE = 32                      # RTX 3050 optimized
LEARNING_RATE = 3e-4                 # Fine-tuning sweet spot
NUM_EPOCHS = 100                     # Max epochs (early stopping enabled)
IMG_SIZE = 224                       # Input resolution
```

---

## 🎯 Expected Performance

| Metric | Target |
|--------|--------|
| Accuracy | >99% |
| F1-Score | >99% |
| Training Time | 2-4 hours |
| GPU Usage | ~3GB VRAM |

---

## 🐛 Quick Fixes

### Out of Memory?
```python
# In config.py:
BATCH_SIZE = 16  # Reduce from 32
```

### Training Too Slow?
```python
# In config.py:
NUM_WORKERS = 2  # Reduce from 4
```

### CUDA Not Found?
```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
```

---

## 📊 Monitoring

### TensorBoard (Real-time)
```bash
tensorboard --logdir=D:\Thesis-I\Dataset\logs
```
Open: http://localhost:6006

### Progress Bars
Training shows live progress:
```
Epoch 1 [Train]: 100%|████████| 125/125 [00:45<00:00]
loss: 0.234, acc: 92.5%
```

---

## 📦 Output Files

After training:
```
D:\Thesis-I\Dataset\
├── models\
│   └── best_model.pth         ← Your trained model
├── logs\
│   └── [TensorBoard files]    ← Training history
└── results\
    ├── confusion_matrix.png   ← Classification visualization
    ├── per_class_metrics.png  ← Performance breakdown
    └── metrics.txt            ← Final scores
```

---

## 🏃 Common Commands

```bash
# Verify everything works
python test_setup.py

# Train model
python train.py

# Evaluate model
python evaluate.py

# Full pipeline (recommended first time)
python run.py --full

# Show configuration
python config.py

# Interactive menu
python run.py
```

---

## ✅ Success Indicators

During training, you should see:
- ✓ GPU usage 80-90% (Task Manager → Performance → GPU)
- ✓ Training accuracy increasing each epoch
- ✓ Validation accuracy > 95% by epoch 20
- ✓ "New best model saved!" messages

Final evaluation should show:
- ✓ Test Accuracy > 99%
- ✓ All F1-scores > 98%
- ✓ Confusion matrix mostly diagonal
- ✓ All files saved successfully

---

## 🆘 Need Help?

1. **Check**: `SETUP_GUIDE.md` for detailed troubleshooting
2. **Read**: `README.md` for full documentation
3. **Review**: Error messages in terminal
4. **Verify**: Dataset path is correct

---

## 🎓 Understanding the Code

### Training Pipeline
```
Data Loading → Augmentation → Model Forward → Loss → Backward → Update → Repeat
```

### Evaluation Pipeline
```
Load Model → Test Data → Predictions → Metrics → Visualizations
```

### Model Architecture
```
EfficientNetV2-S (ImageNet) → Custom Classifier → 10 Classes
```

---

## 💡 Pro Tips

1. **First Run**: Use `python run.py --full` for guided experience
2. **Monitoring**: Keep TensorBoard open during training
3. **Testing**: Start with small `NUM_EPOCHS = 10` to test pipeline
4. **GPU**: Monitor temperature, keep < 85°C
5. **Checkpoints**: Best model auto-saved, no manual intervention needed

---

## 📈 Optimization Suggestions

### For Faster Training
```python
BATCH_SIZE = 64        # If you have >6GB VRAM
NUM_WORKERS = 8        # If you have >8 CPU cores
IMG_SIZE = 224         # Stick with 224, don't increase
```

### For Better Accuracy
```python
NUM_EPOCHS = 150       # More training time
LEARNING_RATE = 1e-4   # Slower, more stable
MODEL_NAME = 'tf_efficientnetv2_m'  # Bigger model
```

### For Experimentation
```python
# Try different models in config.py:
MODEL_NAME = 'convnext_tiny'
MODEL_NAME = 'swin_tiny_patch4_window7_224'
```

---

## 🏆 Achieving >99% Accuracy

Keys to success:
1. ✅ Use pretrained weights (`PRETRAINED = True`)
2. ✅ Strong augmentation (already configured)
3. ✅ Proper learning rate (3e-4 for fine-tuning)
4. ✅ Early stopping (prevents overfitting)
5. ✅ Label smoothing (better generalization)
6. ✅ Mixed precision (stable training)

All of this is **already configured** - just run!

---

**Ready to start? Run:**
```bash
python run.py --full
```

**Questions? Check:**
- `SETUP_GUIDE.md` - Detailed setup
- `README.md` - Full documentation
- Code comments - Inline explanations

---

*Built for NVIDIA RTX 3050 | Windows 11 | Python 3.12 | PyTorch 2.0+*
