# IP102 Pest Classification - Complete Setup Guide

## 📋 Table of Contents
1. [System Requirements](#system-requirements)
2. [Installation](#installation)
3. [VS Code Setup](#vs-code-setup)
4. [Running the Code](#running-the-code)
5. [Troubleshooting](#troubleshooting)
6. [Expected Results](#expected-results)

---

## 🖥️ System Requirements

### Hardware
- **GPU**: NVIDIA RTX 3050 (or any CUDA-compatible GPU)
- **RAM**: 8GB minimum, 16GB recommended
- **Storage**: 10GB free space
- **OS**: Windows 10/11

### Software
- **Python**: 3.8, 3.9, 3.10, 3.11, or 3.12
- **CUDA**: 11.8 or higher (comes with GPU drivers)
- **VS Code**: Latest version

---

## 🚀 Installation

### Method 1: Automated Installation (Recommended)

1. **Download all files** to a folder (e.g., `C:\IP102-Classifier`)

2. **Run the installation script**:
   ```cmd
   install.bat
   ```

3. **Follow the prompts** - the script will:
   - Verify Python installation
   - Create virtual environment (optional)
   - Install PyTorch with CUDA
   - Install all dependencies
   - Create required directories
   - Run setup verification

### Method 2: Manual Installation

1. **Clone/Download** the project files

2. **Create virtual environment** (optional but recommended):
   ```cmd
   python -m venv venv
   venv\Scripts\activate
   ```

3. **Install PyTorch with CUDA**:
   ```cmd
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

4. **Install other dependencies**:
   ```cmd
   pip install -r requirements.txt
   ```

5. **Create directories**:
   ```cmd
   mkdir D:\Thesis-I\Dataset\models
   mkdir D:\Thesis-I\Dataset\logs
   mkdir D:\Thesis-I\Dataset\results
   ```

6. **Verify installation**:
   ```cmd
   python test_setup.py
   ```

---

## 🔧 VS Code Setup

### 1. Install VS Code Extensions

Open VS Code and install these extensions:

1. **Python** (Microsoft) - Essential
   - Extension ID: `ms-python.python`

2. **Pylance** (Microsoft) - IntelliSense
   - Extension ID: `ms-python.vscode-pylance`

3. **Python Indent** - Auto-indentation
   - Extension ID: `KevinRose.vsc-python-indent`

4. **Jupyter** (Optional) - For notebooks
   - Extension ID: `ms-toolsai.jupyter`

### 2. Configure Python Interpreter

1. Press `Ctrl+Shift+P` → Type "Python: Select Interpreter"
2. Choose your Python interpreter:
   - If using venv: Select `.\venv\Scripts\python.exe`
   - Otherwise: Select your system Python

### 3. Create VS Code Workspace Settings

Create `.vscode/settings.json`:

```json
{
    "python.defaultInterpreterPath": "${workspaceFolder}\\venv\\Scripts\\python.exe",
    "python.linting.enabled": true,
    "python.linting.pylintEnabled": false,
    "python.linting.flake8Enabled": true,
    "python.formatting.provider": "black",
    "editor.formatOnSave": true,
    "files.autoSave": "afterDelay",
    "files.autoSaveDelay": 1000,
    "terminal.integrated.env.windows": {
        "PYTHONPATH": "${workspaceFolder}"
    }
}
```

### 4. Create Launch Configuration

Create `.vscode/launch.json`:

```json
{
    "version": "0.2.0",
    "configurations": [
        {
            "name": "Python: Train Model",
            "type": "python",
            "request": "launch",
            "program": "${workspaceFolder}/train.py",
            "console": "integratedTerminal",
            "justMyCode": true
        },
        {
            "name": "Python: Evaluate Model",
            "type": "python",
            "request": "launch",
            "program": "${workspaceFolder}/evaluate.py",
            "console": "integratedTerminal",
            "justMyCode": true
        },
        {
            "name": "Python: Full Pipeline",
            "type": "python",
            "request": "launch",
            "program": "${workspaceFolder}/run.py",
            "args": ["--full"],
            "console": "integratedTerminal",
            "justMyCode": true
        }
    ]
}
```

### 5. Integrated Terminal Setup

1. Open terminal in VS Code: `Ctrl+` ` (backtick)
2. Ensure you're in the project directory
3. Activate virtual environment (if using):
   ```cmd
   venv\Scripts\activate
   ```

---

## ▶️ Running the Code

### Option 1: Using the Run Script (Easiest)

```cmd
# Interactive menu
python run.py

# OR specific commands
python run.py --verify      # Verify setup
python run.py --train       # Train only
python run.py --evaluate    # Evaluate only
python run.py --full        # Complete pipeline
```

### Option 2: Running Individual Scripts

#### Step 1: Verify Setup
```cmd
python test_setup.py
```
**Expected**: All checks should pass ✓

#### Step 2: Train Model
```cmd
python train.py
```
**Expected**: 
- Training starts with progress bars
- Best model saved every improvement
- Training curves generated
- Time: ~2-4 hours for >99% accuracy

#### Step 3: Evaluate Model
```cmd
python evaluate.py
```
**Expected**:
- Detailed metrics printed
- Confusion matrix saved
- Per-class metrics saved

### Option 3: Using VS Code Debugger

1. Press `F5` or click "Run and Debug"
2. Select configuration:
   - "Python: Train Model"
   - "Python: Evaluate Model"
   - "Python: Full Pipeline"

### Option 4: TensorBoard Monitoring

While training, monitor in real-time:

```cmd
tensorboard --logdir=D:\Thesis-I\Dataset\logs
```

Then open: `http://localhost:6006`

---

## 🔍 Troubleshooting

### Issue 1: CUDA Out of Memory

**Error**: `RuntimeError: CUDA out of memory`

**Solutions**:
```python
# In train.py or config.py, reduce batch size:
BATCH_SIZE = 16  # or even 8

# OR reduce image size:
IMG_SIZE = 224  # instead of 384
```

### Issue 2: Import Errors

**Error**: `ModuleNotFoundError: No module named 'xxx'`

**Solutions**:
```cmd
# Reinstall requirements
pip install -r requirements.txt --force-reinstall

# Or install specific package
pip install xxx
```

### Issue 3: CUDA Not Available

**Error**: `CUDA Available: False`

**Solutions**:
1. Check GPU drivers:
   ```cmd
   nvidia-smi
   ```

2. Reinstall PyTorch with CUDA:
   ```cmd
   pip uninstall torch torchvision torchaudio
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

3. Verify CUDA installation:
   ```cmd
   python -c "import torch; print(torch.cuda.is_available())"
   ```

### Issue 4: Dataset Not Found

**Error**: `Dataset root not found: D:\Thesis-I\Dataset`

**Solutions**:
1. Verify dataset path exists
2. Update path in `config.py`:
   ```python
   DATA_ROOT = r'YOUR\ACTUAL\PATH\TO\Dataset'
   ```

### Issue 5: Slow Training

**Causes & Solutions**:

| Cause | Solution |
|-------|----------|
| CPU training | Enable CUDA (see Issue 3) |
| Too many workers | Reduce `NUM_WORKERS` to 2 or 0 |
| Large images | Reduce `IMG_SIZE` to 224 |
| Large batch | Reduce `BATCH_SIZE` to 16 |

### Issue 6: Model Not Converging

**Symptoms**: Validation accuracy stuck < 95%

**Solutions**:
```python
# Try different learning rate
LEARNING_RATE = 1e-4  # Lower for more stable training

# Increase training epochs
NUM_EPOCHS = 150

# Try different model
MODEL_NAME = 'convnext_tiny'
```

---

## 📊 Expected Results

### Training Output

```
Epoch 1/100
Train Loss: 1.2345 | Train Acc: 78.50%
Val Loss: 0.9876 | Val Acc: 82.30%
LR: 0.000300

...

Epoch 45/100
Train Loss: 0.0234 | Train Acc: 99.20%
Val Loss: 0.0289 | Val Acc: 99.10%
LR: 0.000045
✓ New best model saved! Val Acc: 99.10%

Training Complete!
Total Time: 2.34 hours
Best Val Accuracy: 99.10%
```

### Evaluation Output

```
FINAL EVALUATION METRICS
================================================================================
Accuracy:           99.25%
Precision (Macro):  99.18%
Precision (Weighted): 99.27%
Recall (Macro):     99.12%
Recall (Weighted):  99.25%
F1-Score (Macro):   99.15%
F1-Score (Weighted): 99.26%
================================================================================

✓ Confusion matrix saved to: D:\Thesis-I\Dataset\results\confusion_matrix.png
✓ Per-class metrics saved to: D:\Thesis-I\Dataset\results\per_class_metrics.png
```

### Generated Files

After successful execution:

```
D:\Thesis-I\Dataset\
├── models\
│   ├── best_model.pth           # Best model checkpoint
│   ├── final_model.pth          # Final model checkpoint
│   └── training_history.png     # Training curves
├── logs\
│   └── [TensorBoard logs]       # Training logs
└── results\
    ├── confusion_matrix.png     # Confusion matrix
    ├── per_class_metrics.png    # Per-class performance
    └── metrics.txt              # Saved metrics
```

---

## 📝 Quick Commands Cheat Sheet

```bash
# Installation
install.bat                      # Automated setup

# Verification
python test_setup.py             # Verify all components

# Training
python train.py                  # Direct training
python run.py --train            # Using run script

# Evaluation
python evaluate.py               # Direct evaluation
python run.py --evaluate         # Using run script

# Full Pipeline
python run.py --full             # Everything at once

# Monitoring
tensorboard --logdir=D:\Thesis-I\Dataset\logs

# Configuration
python config.py                 # View config
python run.py --config           # View config via run script
```

---

## 🎯 Success Checklist

Before you start, ensure:

- [ ] Python 3.8+ installed
- [ ] NVIDIA GPU drivers installed
- [ ] CUDA available (`nvidia-smi` works)
- [ ] All dependencies installed (`pip list`)
- [ ] Dataset at `D:\Thesis-I\Dataset`
- [ ] Directory structure correct
- [ ] VS Code configured with Python extension
- [ ] Test setup passes (`python test_setup.py`)

During training, verify:

- [ ] GPU utilization > 80% (check Task Manager)
- [ ] Training accuracy increasing
- [ ] Validation accuracy > 95% after 20 epochs
- [ ] No memory errors
- [ ] Checkpoints being saved

After training, confirm:

- [ ] Best model saved
- [ ] Test accuracy > 99%
- [ ] All visualizations generated
- [ ] Confusion matrix shows diagonal dominance

---

## 🆘 Support Resources

### Documentation
- [PyTorch Documentation](https://pytorch.org/docs/)
- [timm Documentation](https://huggingface.co/docs/timm/)
- [Albumentations Documentation](https://albumentations.ai/docs/)

### Common Commands
```bash
# Check package versions
pip list

# Check CUDA version
python -c "import torch; print(torch.version.cuda)"

# Check GPU memory
nvidia-smi

# Clear CUDA cache (if needed)
python -c "import torch; torch.cuda.empty_cache()"
```

---

## 🎓 Understanding the Results

### What is "Good" Performance?

| Metric | Excellent | Good | Needs Improvement |
|--------|-----------|------|-------------------|
| Accuracy | >99% | 95-99% | <95% |
| F1-Score | >99% | 95-99% | <95% |
| Training Time | 2-4 hrs | 4-6 hrs | >6 hrs |
| Convergence | <50 epochs | 50-100 | >100 |

### Interpreting Confusion Matrix

- **Diagonal dominance**: Most values on diagonal = good
- **Off-diagonal values**: Misclassifications
- **Row/column patterns**: Systematic confusion between classes

### When to Stop Training

Stop if:
1. ✅ Validation accuracy > 99%
2. ✅ Training-validation gap < 1%
3. ✅ Early stopping triggered
4. ⏰ Training time > 6 hours (may need hyperparameter adjustment)

---

**Built with ❤️ for agricultural AI research**

*For additional help, refer to README.md or check the inline code comments*
