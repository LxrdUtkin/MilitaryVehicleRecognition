"""
Hierarchical Dataset Preparation Script

This script prepares the dataset for hierarchical classification:
- Level 1: 5 main tank types (T64, T72, T80, Leopard2, Abrams)
- Level 2: Modifications for each main tank type

Dataset split: 50% train, 30% validation, 20% test
"""

import os
import shutil
import random
from pathlib import Path
from collections import defaultdict

# Configuration
DATA_DIR = 'dataset/dataset'  # New dataset location
OUTPUT_DIR = 'hierarchical_dataset'
TRAIN_DIR = os.path.join(OUTPUT_DIR, 'train')
VAL_DIR = os.path.join(OUTPUT_DIR, 'val')
TEST_DIR = os.path.join(OUTPUT_DIR, 'test')

# Main tank types (Level 1)
MAIN_TANKS = ['T64', 'T72', 'T80', 'Leopard2', 'Abrams']

# Dataset split ratios
TRAIN_SPLIT = 0.5
VAL_SPLIT = 0.3
TEST_SPLIT = 0.2

RANDOM_SEED = 42
random.seed(RANDOM_SEED)


def collect_hierarchical_images():
    """Collect images organized by main tank and modification"""
    hierarchical_data = defaultdict(lambda: defaultdict(list))
    
    # Check if data directory exists
    if not os.path.exists(DATA_DIR):
        print(f"Error: Data directory not found: {DATA_DIR}")
        return None
    
    # Iterate through main tank folders
    for main_tank in MAIN_TANKS:
        main_tank_path = os.path.join(DATA_DIR, main_tank)
        
        if not os.path.exists(main_tank_path):
            print(f"⚠ Warning: Main tank folder not found: {main_tank_path}")
            continue
        
        # Iterate through modification folders
        for mod_folder in os.listdir(main_tank_path):
            mod_path = os.path.join(main_tank_path, mod_folder)
            
            if not os.path.isdir(mod_path):
                continue
            
            # Collect all images in this modification folder
            for img_file in os.listdir(mod_path):
                if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                    img_path = os.path.join(mod_path, img_file)
                    hierarchical_data[main_tank][mod_folder].append(img_path)
    
    return hierarchical_data


def split_hierarchical_dataset(hierarchical_data):
    """Split dataset into train/val/test maintaining hierarchy"""
    train_data = defaultdict(lambda: defaultdict(list))
    val_data = defaultdict(lambda: defaultdict(list))
    test_data = defaultdict(lambda: defaultdict(list))
    
    for main_tank, modifications in hierarchical_data.items():
        for mod_name, images in modifications.items():
            # Shuffle images
            random.shuffle(images)
            
            total = len(images)
            if total == 0:
                continue
            
            # Calculate split sizes
            train_count = int(total * TRAIN_SPLIT)
            val_count = int(total * VAL_SPLIT)
            test_count = total - train_count - val_count
            
            # Ensure at least 1 image in each set if possible
            if total >= 3:
                if train_count == 0:
                    train_count = 1
                    test_count = total - 1
                if val_count == 0 and total >= 2:
                    val_count = 1
                    train_count = train_count - 1 if train_count > 1 else train_count
                    test_count = total - train_count - val_count
            
            # Split images
            train_data[main_tank][mod_name] = images[:train_count]
            val_data[main_tank][mod_name] = images[train_count:train_count + val_count]
            test_data[main_tank][mod_name] = images[train_count + val_count:]
            
            print(f"{main_tank}/{mod_name}: {total} total -> "
                  f"{len(train_data[main_tank][mod_name])} train, "
                  f"{len(val_data[main_tank][mod_name])} val, "
                  f"{len(test_data[main_tank][mod_name])} test")
    
    return train_data, val_data, test_data


def copy_hierarchical_images(data_dict, target_dir, level='both'):
    """
    Copy images to target directory.
    
    Args:
        data_dict: Dictionary with structure {main_tank: {modification: [images]}}
        target_dir: Target directory to copy to
        level: 'main' for level 1 (main tanks only), 'mod' for level 2 (modifications), 'both' for both
    """
    for main_tank, modifications in data_dict.items():
        if level in ['main', 'both']:
            # Level 1: Copy all images from this main tank to a single folder
            main_tank_dir = os.path.join(target_dir, 'level1', main_tank)
            os.makedirs(main_tank_dir, exist_ok=True)
            
            for mod_name, images in modifications.items():
                for img_path in images:
                    img_file = os.path.basename(img_path)
                    dest_path = os.path.join(main_tank_dir, f"{mod_name}_{img_file}")
                    shutil.copy2(img_path, dest_path)
        
        if level in ['mod', 'both']:
            # Level 2: Copy images organized by main tank and modification
            for mod_name, images in modifications.items():
                mod_dir = os.path.join(target_dir, 'level2', main_tank, mod_name)
                os.makedirs(mod_dir, exist_ok=True)
                
                for img_path in images:
                    img_file = os.path.basename(img_path)
                    dest_path = os.path.join(mod_dir, img_file)
                    shutil.copy2(img_path, dest_path)


def prepare_hierarchical_dataset():
    """Main function to prepare the hierarchical dataset"""
    print("=" * 60)
    print("Hierarchical Tank Dataset Preparation")
    print("=" * 60)
    print(f"\nMain tanks: {', '.join(MAIN_TANKS)}")
    print(f"Split ratios: Train {TRAIN_SPLIT:.0%}, Val {VAL_SPLIT:.0%}, Test {TEST_SPLIT:.0%}")
    
    # Collect images
    print(f"\nCollecting images from: {DATA_DIR}")
    hierarchical_data = collect_hierarchical_images()
    
    if hierarchical_data is None:
        return
    
    # Print statistics
    print(f"\nFound {len(hierarchical_data)} main tank types:")
    total_images = 0
    for main_tank, modifications in sorted(hierarchical_data.items()):
        tank_total = sum(len(images) for images in modifications.values())
        total_images += tank_total
        print(f"  {main_tank}: {len(modifications)} modifications, {tank_total} images")
        for mod_name, images in sorted(modifications.items()):
            print(f"    - {mod_name}: {len(images)} images")
    
    print(f"\nTotal: {total_images} images")
    
    # Split dataset
    print(f"\nSplitting dataset...")
    train_data, val_data, test_data = split_hierarchical_dataset(hierarchical_data)
    
    # Create output directories
    for split_name, split_dir in [('train', TRAIN_DIR), ('val', VAL_DIR), ('test', TEST_DIR)]:
        os.makedirs(os.path.join(split_dir, 'level1'), exist_ok=True)
        os.makedirs(os.path.join(split_dir, 'level2'), exist_ok=True)
    
    # Copy images
    print(f"\nCopying train images...")
    copy_hierarchical_images(train_data, TRAIN_DIR, level='both')
    
    print(f"Copying validation images...")
    copy_hierarchical_images(val_data, VAL_DIR, level='both')
    
    print(f"Copying test images...")
    copy_hierarchical_images(test_data, TEST_DIR, level='both')
    
    # Print final statistics
    print("\n" + "=" * 60)
    print("Dataset preparation complete!")
    print("=" * 60)
    print(f"\nTrain dataset: {TRAIN_DIR}")
    print(f"Validation dataset: {VAL_DIR}")
    print(f"Test dataset: {TEST_DIR}")
    print(f"\nStructure:")
    print("  - level1/: Main tank classification (5 classes)")
    print("  - level2/: Modification classification (per main tank)")
    
    # Count final images
    def count_images(directory):
        count = 0
        for root, dirs, files in os.walk(directory):
            count += len([f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))])
        return count
    
    train_count = count_images(TRAIN_DIR)
    val_count = count_images(VAL_DIR)
    test_count = count_images(TEST_DIR)
    
    print(f"\nFinal counts:")
    print(f"  Train: {train_count} images")
    print(f"  Validation: {val_count} images")
    print(f"  Test: {test_count} images")
    print(f"  Total: {train_count + val_count + test_count} images")


if __name__ == "__main__":
    prepare_hierarchical_dataset()

