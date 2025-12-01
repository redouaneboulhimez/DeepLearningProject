import os
import sys
import matplotlib.pyplot as plt
from tensorflow.keras.callbacks import ModelCheckpoint, EarlyStopping, ReduceLROnPlateau
from model import create_simple_cnn, create_transfer_learning_model, create_improved_transfer_learning_model
from data_preprocessing import create_data_generators

def train_model(use_transfer_learning=True, base_model='VGG16', epochs=50, batch_size=32, 
                improved_model=False, fine_tune=False):
    """
    Train the vehicle damage detection model
    
    Args:
        use_transfer_learning: Whether to use transfer learning (True) or simple CNN (False)
        base_model: Base model for transfer learning ('VGG16' or 'ResNet50')
        epochs: Number of training epochs
        batch_size: Batch size for training
        improved_model: Whether to use improved transfer learning model
        fine_tune: Whether to fine-tune the model after initial training
    """
    # Paths (adjust based on where you run the script from)
    if os.path.exists('../data/train'):
        train_dir = '../data/train'
        val_dir = '../data/validation'
        model_save_path = '../models/vehicle_damage_model.h5'
        history_path = '../models/training_history.png'
    else:
        # If running from src directory
        train_dir = 'data/train'
        val_dir = 'data/validation'
        project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        model_save_path = os.path.join(project_root, 'models', 'vehicle_damage_model.h5')
        history_path = os.path.join(project_root, 'models', 'training_history.png')
    
    # Create models directory if it doesn't exist
    os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
    
    # Create data generators
    print("=" * 60)
    print("Loading and preprocessing data...")
    print("=" * 60)
    
    if not os.path.exists(train_dir):
        print(f"Error: Training directory {train_dir} does not exist!")
        print("Please organize your data in the following structure:")
        print("  data/train/damaged/")
        print("  data/train/undamaged/")
        print("  data/validation/damaged/")
        print("  data/validation/undamaged/")
        return None, None
    
    train_gen, val_gen = create_data_generators(
        train_dir, 
        val_dir, 
        batch_size=batch_size
    )
    
    # Create model
    print("\n" + "=" * 60)
    print("Creating model...")
    print("=" * 60)
    
    if use_transfer_learning:
        if improved_model:
            model = create_improved_transfer_learning_model(base_model_name=base_model)
            print(f"Using Improved Transfer Learning ({base_model})")
        else:
            model = create_transfer_learning_model(base_model_name=base_model)
            print(f"Using Transfer Learning ({base_model})")
    else:
        model = create_simple_cnn()
        print("Using Simple CNN")
    
    print("\nModel Architecture:")
    model.summary()
    
    # Callbacks
    callbacks = [
        ModelCheckpoint(
            model_save_path,
            monitor='val_accuracy',
            save_best_only=True,
            verbose=1,
            mode='max'
        ),
        EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True,
            verbose=1
        ),
        ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=0.00001,
            verbose=1
        )
    ]
    
    # Train model
    print("\n" + "=" * 60)
    print("Starting training...")
    print("=" * 60)
    
    history = model.fit(
        train_gen,
        epochs=epochs,
        validation_data=val_gen,
        callbacks=callbacks,
        verbose=1
    )
    
    # Fine-tuning if requested
    if fine_tune and use_transfer_learning:
        print("\n" + "=" * 60)
        print("Starting fine-tuning...")
        print("=" * 60)
        
        from model import unfreeze_and_finetune
        model = unfreeze_and_finetune(model, learning_rate=0.0001)
        
        # Continue training with fine-tuning
        history_finetune = model.fit(
            train_gen,
            epochs=epochs // 2,  # Fine-tune for fewer epochs
            validation_data=val_gen,
            callbacks=callbacks,
            verbose=1,
            initial_epoch=len(history.history['loss'])
        )
        
        # Combine histories
        for key in history.history.keys():
            history.history[key].extend(history_finetune.history[key])
    
    # Plot training history
    plot_training_history(history, save_path=history_path)
    
    print("\n" + "=" * 60)
    print("Training completed!")
    print(f"Best model saved to: {model_save_path}")
    print("=" * 60)
    
    return model, history

def plot_training_history(history, save_path='../models/training_history.png'):
    """
    Plot training and validation accuracy/loss
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
    
    # Accuracy
    ax1.plot(history.history['accuracy'], label='Training Accuracy', linewidth=2)
    ax1.plot(history.history['val_accuracy'], label='Validation Accuracy', linewidth=2)
    ax1.set_title('Model Accuracy', fontsize=14, fontweight='bold')
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Accuracy', fontsize=12)
    ax1.legend(fontsize=11)
    ax1.grid(True, alpha=0.3)
    
    # Loss
    ax2.plot(history.history['loss'], label='Training Loss', linewidth=2)
    ax2.plot(history.history['val_loss'], label='Validation Loss', linewidth=2)
    ax2.set_title('Model Loss', fontsize=14, fontweight='bold')
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Loss', fontsize=12)
    ax2.legend(fontsize=11)
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    print(f"\nTraining history saved to {save_path}")
    plt.close()

if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description='Train Vehicle Damage Detection Model')
    parser.add_argument('--transfer', action='store_true', default=True,
                        help='Use transfer learning (default: True)')
    parser.add_argument('--simple', action='store_true', default=False,
                        help='Use simple CNN instead of transfer learning')
    parser.add_argument('--base-model', type=str, default='VGG16',
                        choices=['VGG16', 'ResNet50'],
                        help='Base model for transfer learning (default: VGG16)')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Number of training epochs (default: 50)')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Batch size (default: 32)')
    parser.add_argument('--improved', action='store_true', default=False,
                        help='Use improved transfer learning model')
    parser.add_argument('--fine-tune', action='store_true', default=False,
                        help='Fine-tune the model after initial training')
    
    args = parser.parse_args()
    
    # Override transfer learning if simple is specified
    use_transfer = args.transfer and not args.simple
    
    # Start training
    model, history = train_model(
        use_transfer_learning=use_transfer,
        base_model=args.base_model,
        epochs=args.epochs,
        batch_size=args.batch_size,
        improved_model=args.improved,
        fine_tune=args.fine_tune
    )

