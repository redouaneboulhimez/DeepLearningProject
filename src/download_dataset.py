import os
import shutil
import kagglehub
import numpy as np
from pathlib import Path

def download_and_organize_dataset(dataset_name="anujms/car-damage-detection", 
                                  output_dir="../data",
                                  train_ratio=0.7, 
                                  val_ratio=0.15, 
                                  test_ratio=0.15):
    """
    Download dataset from Kaggle and organize it into train/validation/test splits
    
    Args:
        dataset_name: Kaggle dataset identifier
        output_dir: Directory to organize the data
        train_ratio: Proportion for training
        val_ratio: Proportion for validation
        test_ratio: Proportion for testing
    """
    print("=" * 60)
    print("Downloading dataset from Kaggle...")
    print("=" * 60)
    
    # Download dataset
    try:
        path = kagglehub.dataset_download(dataset_name)
        print(f"Dataset downloaded to: {path}")
    except Exception as e:
        print(f"Error downloading dataset: {e}")
        print("\nMake sure you have:")
        print("1. Installed kagglehub: pip install kagglehub")
        print("2. Authenticated with Kaggle (may require kaggle.json credentials)")
        return False
    
    # Explore the downloaded dataset structure
    print("\n" + "=" * 60)
    print("Exploring dataset structure...")
    print("=" * 60)
    
    dataset_path = Path(path)
    print(f"Dataset root: {dataset_path}")
    
    # List all files and directories
    all_items = list(dataset_path.rglob("*"))
    print(f"\nFound {len(all_items)} items in dataset")
    
    # Find image directories
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp'}
    image_files = [item for item in all_items if item.suffix.lower() in image_extensions]
    print(f"Found {len(image_files)} image files")
    
    # Try to identify the structure
    # Common structures:
    # 1. data/train/damaged/ and data/train/undamaged/
    # 2. train/damaged/ and train/undamaged/
    # 3. damaged/ and undamaged/
    # 4. data1a/training/00-damage and data1a/training/01-whole (this dataset)
    
    # Look for specific patterns in this dataset
    training_damaged = None
    training_undamaged = None
    validation_damaged = None
    validation_undamaged = None
    
    # Find directories with images and check for specific patterns
    for item in dataset_path.rglob("*"):
        if item.is_dir():
            dir_name = item.name.lower()
            path_str = str(item).lower()
            
            # Check for 00-damage pattern (damaged)
            if '00-damage' in dir_name or ('damage' in dir_name and '00' in dir_name):
                if 'training' in path_str or 'train' in path_str:
                    training_damaged = item
                elif 'validation' in path_str or 'val' in path_str:
                    validation_damaged = item
            # Check for 01-whole pattern (undamaged)
            elif '01-whole' in dir_name or ('whole' in dir_name and '01' in dir_name):
                if 'training' in path_str or 'train' in path_str:
                    training_undamaged = item
                elif 'validation' in path_str or 'val' in path_str:
                    validation_undamaged = item
            # Fallback: look for damage/damaged keywords
            elif 'damage' in dir_name and training_damaged is None and 'training' in path_str:
                training_damaged = item
            elif 'damage' in dir_name and validation_damaged is None and 'validation' in path_str:
                validation_damaged = item
            # Fallback: look for whole/undamaged keywords
            elif ('whole' in dir_name or 'undamaged' in dir_name) and training_undamaged is None and 'training' in path_str:
                training_undamaged = item
            elif ('whole' in dir_name or 'undamaged' in dir_name) and validation_undamaged is None and 'validation' in path_str:
                validation_undamaged = item
    
    # If we found the specific structure (training/validation already split)
    if training_damaged and training_undamaged:
        print(f"\nFound dataset with existing train/validation splits:")
        print(f"  Training - Damaged: {training_damaged}")
        print(f"  Training - Undamaged: {training_undamaged}")
        if validation_damaged:
            print(f"  Validation - Damaged: {validation_damaged}")
        if validation_undamaged:
            print(f"  Validation - Undamaged: {validation_undamaged}")
        
        # Use existing splits
        damaged_dir = training_damaged
        undamaged_dir = training_undamaged
        val_damaged_dir = validation_damaged
        val_undamaged_dir = validation_undamaged
        use_existing_splits = True
    else:
        # Try to find any directories with images
        dirs_with_images = {}
        for item in dataset_path.rglob("*"):
            if item.is_dir():
                img_count = len([f for f in item.glob("*") if f.suffix.lower() in image_extensions])
                if img_count > 0:
                    dirs_with_images[item] = img_count
        
        if len(dirs_with_images) == 0:
            print("\nError: No directories with images found!")
            return False
        
        # Try to identify damaged/undamaged from directory names
        damaged_dir = None
        undamaged_dir = None
        
        for dir_path, img_count in dirs_with_images.items():
            dir_name = str(dir_path).lower()
            if 'damage' in dir_name and damaged_dir is None:
                damaged_dir = dir_path
            elif ('whole' in dir_name or 'undamaged' in dir_name) and undamaged_dir is None:
                undamaged_dir = dir_path
        
        if damaged_dir is None or undamaged_dir is None:
            print("\nCould not automatically identify damaged/undamaged directories.")
            print("Please manually specify the directories or organize the dataset.")
            print("\nFound directories with images:")
            for dir_path, img_count in sorted(dirs_with_images.items(), key=lambda x: x[1], reverse=True):
                print(f"  {dir_path}: {img_count} images")
            return False
        
        val_damaged_dir = None
        val_undamaged_dir = None
        use_existing_splits = False
        print(f"\nIdentified directories:")
        print(f"  Damaged: {damaged_dir}")
        print(f"  Undamaged: {undamaged_dir}")
    
    # Create output directory structure
    # Convert to absolute path - prefer project's data directory
    current_dir = Path.cwd()
    if current_dir.name == 'DLProjet' or 'DLProjet' in str(current_dir):
        # We're in or near the project directory
        if output_dir.startswith('..'):
            output_path = current_dir / 'data'
        else:
            output_path = (current_dir / output_dir).resolve()
    else:
        # Use the provided path
        if not os.path.isabs(output_dir):
            script_dir = Path(__file__).parent.parent
            output_path = (script_dir / output_dir).resolve()
        else:
            output_path = Path(output_dir).resolve()
    splits = {
        'train': train_ratio,
        'validation': val_ratio,
        'test': test_ratio
    }
    
    for split_name in splits.keys():
        for class_name in ['damaged', 'undamaged']:
            (output_path / split_name / class_name).mkdir(parents=True, exist_ok=True)
    
    # Organize images
    print("\n" + "=" * 60)
    print("Organizing images into train/validation/test splits...")
    print("=" * 60)
    
    if use_existing_splits:
        # Use existing train/validation splits from dataset
        # Copy training data
        print("\nCopying training data...")
        for class_name, source_dir in [('damaged', damaged_dir), ('undamaged', undamaged_dir)]:
            if source_dir is None:
                continue
            image_files = [f for f in source_dir.glob("*") 
                          if f.suffix.lower() in image_extensions]
            dest_dir = output_path / 'train' / class_name
            copied = 0
            for file in image_files:
                dest_file = dest_dir / file.name
                # Handle duplicate names
                counter = 1
                while dest_file.exists():
                    stem = file.stem
                    suffix = file.suffix
                    dest_file = dest_dir / f"{stem}_{counter}{suffix}"
                    counter += 1
                shutil.copy2(file, dest_file)
                copied += 1
            print(f"  {class_name}/train: {copied} images")
        
        # Copy validation data
        print("\nCopying validation data...")
        for class_name, source_dir in [('damaged', val_damaged_dir), ('undamaged', val_undamaged_dir)]:
            if source_dir is None:
                continue
            image_files = [f for f in source_dir.glob("*") 
                          if f.suffix.lower() in image_extensions]
            dest_dir = output_path / 'validation' / class_name
            copied = 0
            for file in image_files:
                dest_file = dest_dir / file.name
                # Handle duplicate names
                counter = 1
                while dest_file.exists():
                    stem = file.stem
                    suffix = file.suffix
                    dest_file = dest_dir / f"{stem}_{counter}{suffix}"
                    counter += 1
                shutil.copy2(file, dest_file)
                copied += 1
            print(f"  {class_name}/validation: {copied} images")
        
        # Split validation data to create test set
        print("\nCreating test set from validation data...")
        for class_name in ['damaged', 'undamaged']:
            val_dir = output_path / 'validation' / class_name
            test_dir = output_path / 'test' / class_name
            
            image_files = [f for f in val_dir.glob("*") 
                          if f.suffix.lower() in image_extensions]
            
            if len(image_files) == 0:
                continue
            
            # Shuffle and split validation into validation and test
            np.random.seed(42)
            np.random.shuffle(image_files)
            
            # Use 50% for validation, 50% for test (or adjust based on test_ratio)
            n_val = int(len(image_files) * (1 - test_ratio))
            val_files = image_files[:n_val]
            test_files = image_files[n_val:]
            
            # Move test files
            for file in test_files:
                dest_file = test_dir / file.name
                shutil.move(str(file), str(dest_file))
            
            print(f"  {class_name}/test: {len(test_files)} images (moved from validation)")
            print(f"  {class_name}/validation: {len(val_files)} images (remaining)")
    else:
        # Split data manually
        for class_name, source_dir in [('damaged', damaged_dir), ('undamaged', undamaged_dir)]:
            # Get all images
            image_files = [f for f in source_dir.glob("*") 
                          if f.suffix.lower() in image_extensions]
            
            if len(image_files) == 0:
                print(f"Warning: No images found in {source_dir}")
                continue
            
            # Shuffle
            np.random.seed(42)  # For reproducibility
            np.random.shuffle(image_files)
            
            # Calculate split indices
            n_total = len(image_files)
            n_train = int(n_total * train_ratio)
            n_val = int(n_total * val_ratio)
            
            # Split files
            train_files = image_files[:n_train]
            val_files = image_files[n_train:n_train + n_val]
            test_files = image_files[n_train + n_val:]
            
            # Copy files
            for split_name, files in [('train', train_files), ('validation', val_files), ('test', test_files)]:
                dest_dir = output_path / split_name / class_name
                copied = 0
                for file in files:
                    dest_file = dest_dir / file.name
                    # Handle duplicate names
                    counter = 1
                    while dest_file.exists():
                        stem = file.stem
                        suffix = file.suffix
                        dest_file = dest_dir / f"{stem}_{counter}{suffix}"
                        counter += 1
                    shutil.copy2(file, dest_file)
                    copied += 1
                print(f"  {class_name}/{split_name}: {copied} images")
    
    print("\n" + "=" * 60)
    print("Dataset organization complete!")
    print(f"Data organized in: {output_path.absolute()}")
    print("=" * 60)
    
    return True

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Download and organize Kaggle dataset')
    parser.add_argument('--dataset', type=str, default="anujms/car-damage-detection",
                        help='Kaggle dataset identifier')
    parser.add_argument('--output', type=str, default="../data",
                        help='Output directory for organized data')
    parser.add_argument('--train-ratio', type=float, default=0.7,
                        help='Training data ratio (default: 0.7)')
    parser.add_argument('--val-ratio', type=float, default=0.15,
                        help='Validation data ratio (default: 0.15)')
    parser.add_argument('--test-ratio', type=float, default=0.15,
                        help='Test data ratio (default: 0.15)')
    
    args = parser.parse_args()
    
    # Verify ratios
    total_ratio = args.train_ratio + args.val_ratio + args.test_ratio
    if abs(total_ratio - 1.0) > 0.01:
        print(f"Error: Ratios must sum to 1.0 (got {total_ratio})")
        exit(1)
    
    download_and_organize_dataset(
        dataset_name=args.dataset,
        output_dir=args.output,
        train_ratio=args.train_ratio,
        val_ratio=args.val_ratio,
        test_ratio=args.test_ratio
    )