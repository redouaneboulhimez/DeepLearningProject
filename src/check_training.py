"""
Simple script to check training status
"""
import os
from pathlib import Path

def check_training_status():
    """Check if training has completed and model exists"""
    model_path = Path("models/vehicle_damage_model.h5")
    if not model_path.exists():
        model_path = Path("../models/vehicle_damage_model.h5")
    
    history_path = Path("models/training_history.png")
    if not history_path.exists():
        history_path = Path("../models/training_history.png")
    
    print("=" * 60)
    print("Training Status Check")
    print("=" * 60)
    
    if model_path.exists():
        size_mb = model_path.stat().st_size / (1024 * 1024)
        print(f"[OK] Model found: {model_path}")
        print(f"     Size: {size_mb:.2f} MB")
        from datetime import datetime
        mod_time = datetime.fromtimestamp(model_path.stat().st_mtime)
        print(f"     Last modified: {mod_time.strftime('%Y-%m-%d %H:%M:%S')}")
    else:
        print("[!] Model not found - training may still be in progress")
    
    if history_path.exists():
        print(f"[OK] Training history plot found: {history_path}")
    else:
        print("[...] Training history plot not yet created")
    
    print("\nTo check if training is running:")
    print("  - Look for Python processes in Task Manager")
    print("  - Check CPU/GPU usage")
    print("\nTo test the model:")
    print("  python src/predict.py <image_path>")
    print("=" * 60)

if __name__ == "__main__":
    check_training_status()

