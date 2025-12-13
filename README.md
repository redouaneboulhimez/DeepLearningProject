# Vehicle Damage Detection using CNN

A deep learning project to detect vehicle damage using Convolutional Neural Networks (CNN).

## Project Structure

```
DLProjet/
├── data/
│   ├── train/
│   │   ├── damaged/
│   │   └── undamaged/
│   ├── validation/
│   │   ├── damaged/
│   │   └── undamaged/
│   └── test/
│       ├── damaged/
│       └── undamaged/
├── models/
│   └── (trained models will be saved here)
├── src/
│   ├── data_preprocessing.py  # Data loading and preprocessing
│   ├── model.py               # CNN model definitions
│   ├── train.py              # Training script
│   ├── predict.py            # Prediction script
│   └── app.py                # Web interface (Streamlit)
├── requirements.txt
└── README.md
```

## Setup

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Organize Your Data

Place your images in the following structure:

- **Training images**: `data/train/damaged/` and `data/train/undamaged/`
- **Validation images**: `data/validation/damaged/` and `data/validation/undamaged/`
- **Test images**: `data/test/damaged/` and `data/test/undamaged/`

**Recommended dataset size:**
- At least 200-300 images per class (damaged/undamaged)
- Balanced classes (similar number of images in each)
- 70% train, 15% validation, 15% test split

### 3. Train the Model

#### Basic Training (Transfer Learning with VGG16):
```bash
python src/train.py
```

#### Advanced Options:
```bash
# Use simple CNN instead of transfer learning
python src/train.py --simple

# Use ResNet50 as base model
python src/train.py --base-model ResNet50

# Use improved transfer learning model
python src/train.py --improved

# Fine-tune the model
python src/train.py --fine-tune

# Custom epochs and batch size
python src/train.py --epochs 100 --batch-size 16
```

### 4. Make Predictions

#### Option A: Web Interface (Recommended) 🚀
Launch the interactive web interface with drag-and-drop support:

```bash
streamlit run src/app.py
```

This will open a web browser with a user-friendly interface where you can:
- Drag and drop single images for instant predictions
- Upload multiple images for batch processing
- View results with visual feedback
- Download results as CSV

#### Option B: Command Line

**Single Image:**
```bash
python src/predict.py path/to/image.jpg
```

**Batch Processing:**
```bash
python src/predict.py path/to/images/ --batch
```

**Interactive Mode:**
```bash
python src/predict.py
# Then enter the image path when prompted
```

## Model Architectures

### Option 1: Simple CNN (from scratch)
- 4 convolutional blocks with batch normalization
- Fully connected layers with dropout
- Good for learning from scratch

### Option 2: Transfer Learning with VGG16 (Recommended)
- Pre-trained VGG16 base model
- Custom classification head
- Better performance with limited data
- Faster training

### Option 3: Transfer Learning with ResNet50
- Pre-trained ResNet50 base model
- Deeper architecture
- Good for complex patterns

### Option 4: Improved Transfer Learning
- Enhanced classification head
- More layers and batch normalization
- Best for high accuracy requirements

## Features

- **Data Augmentation**: Automatic image augmentation during training
- **Early Stopping**: Prevents overfitting
- **Learning Rate Reduction**: Adaptive learning rate
- **Model Checkpointing**: Saves best model automatically
- **Training Visualization**: Generates accuracy/loss plots
- **Batch Prediction**: Process multiple images at once

## Usage Examples

### Training Examples

```bash
# Quick start with default settings
python src/train.py

# Train with more epochs
python src/train.py --epochs 100

# Use improved model with fine-tuning
python src/train.py --improved --fine-tune --epochs 50
```

### Prediction Examples

```bash
# Predict on single image
python src/predict.py data/test/damaged/car1.jpg

# Predict on all images in a directory
python src/predict.py data/test/ --batch

# Use custom model
python src/predict.py image.jpg --model models/custom_model.h5
```

## Tips for Best Results

1. **Data Quality**: Use clear, well-lit images of vehicles
2. **Balanced Dataset**: Ensure similar number of damaged/undamaged images
3. **Data Augmentation**: Already included in the training script
4. **Transfer Learning**: Recommended for beginners (better with less data)
5. **Fine-tuning**: Use after initial training for better accuracy
6. **Monitor Training**: Check the training history plots in `models/`

## Troubleshooting

### Model not found error
- Make sure you've trained the model first using `train.py`
- Check that the model file exists in `models/vehicle_damage_model.h5`

### Out of memory error
- Reduce batch size: `--batch-size 16` or `--batch-size 8`
- Use smaller images or reduce model complexity

### Low accuracy
- Add more training data
- Use transfer learning: `--transfer`
- Try fine-tuning: `--fine-tune`
- Use improved model: `--improved`

## Requirements

- Python 3.8+
- TensorFlow 2.16.1
- NumPy
- OpenCV
- Matplotlib
- scikit-learn
- Streamlit (for web interface)

## License

This project is for educational purposes.

## Next Steps

1. Collect or download a vehicle damage dataset
2. Organize images into the data folders
3. Run training: `python src/train.py`
4. Test predictions: `python src/predict.py path/to/image.jpg`
5. Experiment with different models and hyperparameters

