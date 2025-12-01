import cv2
import numpy as np
import os
import sys
from tensorflow.keras.models import load_model

def predict_damage(image_path, model_path=None, show_image=True):
    """
    Predict if a vehicle is damaged or not
    
    Args:
        image_path: Path to the image file
        model_path: Path to the saved model (default: looks in ../models/)
        show_image: Whether to display the image with prediction
    
    Returns:
        result: "DAMAGED" or "UNDAMAGED"
        confidence: Confidence percentage
    """
    # Find model path
    if model_path is None:
        if os.path.exists('../models/vehicle_damage_model.h5'):
            model_path = '../models/vehicle_damage_model.h5'
        elif os.path.exists('models/vehicle_damage_model.h5'):
            model_path = 'models/vehicle_damage_model.h5'
        else:
            print("Error: Model file not found!")
            print("Please train the model first using train.py")
            return None, None
    
    if not os.path.exists(model_path):
        print(f"Error: Model file {model_path} does not exist!")
        print("Please train the model first using train.py")
        return None, None
    
    # Load model
    print(f"Loading model from {model_path}...")
    try:
        model = load_model(model_path)
        print("Model loaded successfully!")
    except Exception as e:
        print(f"Error loading model: {e}")
        return None, None
    
    # Check if image exists
    if not os.path.exists(image_path):
        print(f"Error: Image file {image_path} does not exist!")
        return None, None
    
    # Load and preprocess image
    try:
        img = cv2.imread(image_path)
        if img is None:
            print(f"Error: Could not read image from {image_path}")
            return None, None
        
        # Store original for display
        img_original = img.copy()
        
        # Preprocess
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img = cv2.resize(img, (224, 224))
        img = img.astype('float32') / 255.0
        img = np.expand_dims(img, axis=0)  # Add batch dimension
        
        # Predict
        print("Making prediction...")
        prediction = model.predict(img, verbose=0)[0][0]
        
        # Interpret result
        if prediction > 0.5:
            result = "UNDAMAGED"
            confidence = prediction * 100
        else:
            result = "DAMAGED"
            confidence = (1 - prediction) * 100
        
        # Display results
        print("\n" + "=" * 60)
        print("PREDICTION RESULTS")
        print("=" * 60)
        print(f"Image: {os.path.basename(image_path)}")
        print(f"Prediction: {result}")
        print(f"Confidence: {confidence:.2f}%")
        print(f"Raw Score: {prediction:.4f}")
        print("=" * 60)
        
        # Show image if requested
        if show_image:
            import matplotlib.pyplot as plt
            
            img_display = cv2.cvtColor(img_original, cv2.COLOR_BGR2RGB)
            plt.figure(figsize=(10, 6))
            plt.imshow(img_display)
            plt.title(f'Prediction: {result} (Confidence: {confidence:.2f}%)', 
                     fontsize=14, fontweight='bold', 
                     color='red' if result == 'DAMAGED' else 'green')
            plt.axis('off')
            plt.tight_layout()
            plt.show()
        
        return result, confidence
        
    except Exception as e:
        print(f"Error processing image: {e}")
        import traceback
        traceback.print_exc()
        return None, None

def predict_batch(image_dir, model_path=None):
    """
    Predict on multiple images in a directory
    
    Args:
        image_dir: Directory containing images
        model_path: Path to the saved model
    """
    if not os.path.exists(image_dir):
        print(f"Error: Directory {image_dir} does not exist!")
        return
    
    # Find model path
    if model_path is None:
        if os.path.exists('../models/vehicle_damage_model.h5'):
            model_path = '../models/vehicle_damage_model.h5'
        elif os.path.exists('models/vehicle_damage_model.h5'):
            model_path = 'models/vehicle_damage_model.h5'
        else:
            print("Error: Model file not found!")
            return
    
    # Load model
    print(f"Loading model from {model_path}...")
    model = load_model(model_path)
    
    # Get all image files
    image_files = [f for f in os.listdir(image_dir) 
                   if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    
    if len(image_files) == 0:
        print(f"No image files found in {image_dir}")
        return
    
    print(f"\nProcessing {len(image_files)} images...")
    print("=" * 60)
    
    results = []
    for filename in image_files:
        image_path = os.path.join(image_dir, filename)
        result, confidence = predict_damage(image_path, model_path, show_image=False)
        if result:
            results.append((filename, result, confidence))
            print(f"{filename}: {result} ({confidence:.2f}%)")
    
    print("=" * 60)
    print(f"\nSummary:")
    damaged_count = sum(1 for _, r, _ in results if r == "DAMAGED")
    undamaged_count = sum(1 for _, r, _ in results if r == "UNDAMAGED")
    print(f"Damaged: {damaged_count}")
    print(f"Undamaged: {undamaged_count}")
    
    return results

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Predict Vehicle Damage')
    parser.add_argument('image_path', type=str, nargs='?',
                        help='Path to image file or directory')
    parser.add_argument('--model', type=str, default=None,
                        help='Path to model file')
    parser.add_argument('--batch', action='store_true',
                        help='Process all images in a directory')
    parser.add_argument('--no-display', action='store_true',
                        help='Do not display the image')
    
    args = parser.parse_args()
    
    if args.image_path is None:
        # Interactive mode
        image_path = input("Enter path to vehicle image (or directory for batch): ").strip()
        if not image_path:
            print("No path provided. Exiting.")
            sys.exit(1)
    else:
        image_path = args.image_path
    
    if args.batch or os.path.isdir(image_path):
        # Batch processing
        predict_batch(image_path, args.model)
    else:
        # Single image
        predict_damage(image_path, args.model, show_image=not args.no_display)

