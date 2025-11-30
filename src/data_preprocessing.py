import os
import cv2
import numpy as np
from sklearn.model_selection import train_test_split
from tensorflow.keras.preprocessing.image import ImageDataGenerator

def load_images_from_directory(directory, target_size=(224, 224)):
    """
    Load and preprocess images from a directory
    
    Args:
        directory: Path to directory containing images
        target_size: Target size for resizing images (width, height)
    
    Returns:
        images: Numpy array of preprocessed images
        labels: Numpy array of labels (0 for undamaged, 1 for damaged)
    """
    images = []
    labels = []
    
    if not os.path.exists(directory):
        print(f"Warning: Directory {directory} does not exist!")
        return np.array(images), np.array(labels)
    
    for filename in os.listdir(directory):
        if filename.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp')):
            img_path = os.path.join(directory, filename)
            try:
                img = cv2.imread(img_path)
                if img is None:
                    print(f"Warning: Could not read image {img_path}")
                    continue
                    
                img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                img = cv2.resize(img, target_size)
                img = img.astype('float32') / 255.0  # Normalize to [0,1]
                
                images.append(img)
                # Label: 0 for undamaged, 1 for damaged
                label = 1 if 'damaged' in directory.lower() else 0
                labels.append(label)
            except Exception as e:
                print(f"Error processing {img_path}: {e}")
                continue
    
    print(f"Loaded {len(images)} images from {directory}")
    return np.array(images), np.array(labels)

def create_data_generators(train_dir, val_dir, batch_size=32, target_size=(224, 224)):
    """
    Create data generators with augmentation for training
    
    Args:
        train_dir: Directory containing training data (with damaged/undamaged subdirectories)
        val_dir: Directory containing validation data (with damaged/undamaged subdirectories)
        batch_size: Batch size for training
        target_size: Target size for images
    
    Returns:
        train_generator: Training data generator
        validation_generator: Validation data generator
    """
    # Data augmentation for training
    train_datagen = ImageDataGenerator(
        rescale=1./255,
        rotation_range=20,
        width_shift_range=0.2,
        height_shift_range=0.2,
        horizontal_flip=True,
        zoom_range=0.2,
        fill_mode='nearest',
        brightness_range=[0.8, 1.2]
    )
    
    # Only rescaling for validation (no augmentation)
    val_datagen = ImageDataGenerator(rescale=1./255)
    
    train_generator = train_datagen.flow_from_directory(
        train_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=True,
        color_mode='rgb'
    )
    
    validation_generator = val_datagen.flow_from_directory(
        val_dir,
        target_size=target_size,
        batch_size=batch_size,
        class_mode='binary',
        shuffle=False,
        color_mode='rgb'
    )
    
    print(f"Found {train_generator.samples} training images")
    print(f"Found {validation_generator.samples} validation images")
    print(f"Class indices: {train_generator.class_indices}")
    
    return train_generator, validation_generator

def split_data(data_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Split data from a single directory into train/validation/test sets
    
    Args:
        data_dir: Directory containing 'damaged' and 'undamaged' subdirectories
        train_ratio: Proportion of data for training
        val_ratio: Proportion of data for validation
        test_ratio: Proportion of data for testing
    """
    import shutil
    
    # Verify ratios sum to 1
    assert abs(train_ratio + val_ratio + test_ratio - 1.0) < 0.01, "Ratios must sum to 1.0"
    
    for class_name in ['damaged', 'undamaged']:
        source_dir = os.path.join(data_dir, class_name)
        if not os.path.exists(source_dir):
            print(f"Warning: {source_dir} does not exist, skipping...")
            continue
        
        # Get all image files
        image_files = [f for f in os.listdir(source_dir) 
                      if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
        
        # Shuffle
        np.random.shuffle(image_files)
        
        # Calculate split indices
        n_total = len(image_files)
        n_train = int(n_total * train_ratio)
        n_val = int(n_total * val_ratio)
        
        # Split files
        train_files = image_files[:n_train]
        val_files = image_files[n_train:n_train + n_val]
        test_files = image_files[n_train + n_val:]
        
        # Create destination directories
        for split_name, files in [('train', train_files), ('validation', val_files), ('test', test_files)]:
            dest_dir = os.path.join('..', 'data', split_name, class_name)
            os.makedirs(dest_dir, exist_ok=True)
            
            # Copy files
            for file in files:
                src = os.path.join(source_dir, file)
                dst = os.path.join(dest_dir, file)
                shutil.copy2(src, dst)
            
            print(f"Copied {len(files)} {class_name} images to {split_name}")

