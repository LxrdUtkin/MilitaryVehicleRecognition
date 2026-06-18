"""
Dataset Preparation Script

This script organizes tank images from the images/ directory into train/test splits
and organizes them by class for PyTorch ImageFolder.
All modifications of the same tank are grouped into one class.
"""

import os
import shutil
import random
from pathlib import Path
from collections import defaultdict

# Configuration
DATA_DIR = '../images'
OUTPUT_DIR = 'prepared_dataset'
TRAIN_DIR = os.path.join(OUTPUT_DIR, 'train')
TEST_DIR = os.path.join(OUTPUT_DIR, 'test')

# Complete tank classes - grouped by main tank type
TANK_CLASSES = [
    # American
    'Abrams', 'M60',
    # Russian/Soviet
    'T72', 'T80', 'T90', 'T64', 'T55', 'T62', 'Armata',
    # German
    'Leopard2',
    # British
    'Challenger', 'Chieftain',
    # Israeli
    'Merkava',
    # French
    'Leclerc', 'AMX',
    # Chinese
    'Type99', 'Type96', 'Type90', 'Type74', 'Type98', 'Type80', 'Type63', 'Type62', 'VT',
    # South Korean
    'K1', 'K2',
    # Indian
    'Arjun',
    # Turkish
    'Altay',
    # Ukrainian
    'Oplot', 'T84',
    # Polish
    'PT91',
    # Iranian
    'Zulfiqar', 'Karrar',
    # Pakistani
    'AlKhalid',
    # Other
    'M84', 'Ariete', 'Osorio', 'PL01', 'Revolution', 'Sabra', 'M95', 'M90', 'TAM', 'CV90', 'Sprut'
]

# Complete mapping - all tank modifications grouped by main class
CLASS_MAPPING = {
    # ========== AMERICAN TANKS ==========
    # Abrams family
    'm1_abrams': 'Abrams',
    'm1a1_abrams': 'Abrams',
    'm1a2_abrams': 'Abrams',
    'm1a2_sep': 'Abrams',
    'tusk': 'Abrams',
    
    # M60 family
    'm60_patton': 'M60',
    'm60_phoenix': 'M60',
    'm60a2': 'M60',
    'm60a3': 'M60',
    'super_m60': 'M60',
    'magach_7': 'M60',  # Israeli M60 variant
    'sabra': 'M60',  # Israeli M60 upgrade
    
    # ========== RUSSIAN/SOVIET TANKS ==========
    # T72 family
    't72': 'T72',
    't72b3': 'T72',
    't72b4': 'T72',
    't72m2_moderna': 'T72',
    't72m4': 'T72',
    't72ua1': 'T72',
    'bmpt_72': 'T72',  # BMPT based on T72
    'bmt_72': 'T72',
    
    # T80 family
    't80': 'T80',
    't80b': 'T80',
    't80bvm': 'T80',
    't80u': 'T80',
    't80ud': 'T80',
    't80um1_bars': 'T80',
    
    # T90 family
    't90': 'T90',
    't90m': 'T90',
    't90ms_tagil': 'T90',
    
    # T64 family
    't64': 'T64',
    't64b1m': 'T64',
    't64bm_bulat': 'T64',
    't64e': 'T64',
    
    # T55 family
    't55': 'T55',
    't55_enigma': 'T55',
    
    # T62
    't62': 'T62',
    
    # Armata family
    'armata': 'Armata',
    't12_black_eagle': 'Armata',  # Related to Armata
    
    # ========== GERMAN TANKS ==========
    # Leopard 2 family
    'leopard_2': 'Leopard2',
    'leopard_2a4m_can': 'Leopard2',
    'leopard_2a5': 'Leopard2',
    'leopard_2a6': 'Leopard2',
    'leopard_2a7': 'Leopard2',
    'leopard_2ng': 'Leopard2',
    'leopard_2pl': 'Leopard2',
    'leopard': 'Leopard2',  # Leopard 1, but grouping with Leopard 2
    'leopard_c2': 'Leopard2',
    'ruag_leopard_upgrade': 'Leopard2',
    
    # ========== BRITISH TANKS ==========
    # Challenger family
    'challenger_1': 'Challenger',
    'challenger_2': 'Challenger',
    
    # Chieftain
    'chieftain': 'Chieftain',
    'chieftain_untold_story': 'Chieftain',
    
    # ========== ISRAELI TANKS ==========
    # Merkava family
    'merkava_mk1': 'Merkava',
    'merkava_mk2': 'Merkava',
    'merkava_mk3': 'Merkava',
    'merkava_mk4': 'Merkava',
    'merkava_mk4_meil_ruach': 'Merkava',
    
    # ========== FRENCH TANKS ==========
    # Leclerc
    'leclerc': 'Leclerc',
    
    # AMX family
    'amx_13': 'AMX',
    'amx_30': 'AMX',
    'amx_32': 'AMX',
    'amx_40': 'AMX',
    
    # ========== CHINESE TANKS ==========
    # Type 99 family
    'type_99': 'Type99',
    'type_99g': 'Type99',
    
    # Type 96
    'type_96': 'Type96',
    
    # Type 90
    'type_90': 'Type90',
    'type_90_II': 'Type90',
    
    # Type 74
    'type_74': 'Type74',
    
    # Type 98
    'type_98': 'Type98',
    
    # Type 80
    'type_80': 'Type80',
    
    # Type 63 family
    'type_63': 'Type63',
    'type_63a': 'Type63',
    
    # Type 62
    'type_62': 'Type62',
    
    # VT family
    'vt2': 'VT',
    'vt4': 'VT',
    'vt5': 'VT',
    
    # ========== SOUTH KOREAN TANKS ==========
    # K1 family
    'k1': 'K1',
    'k1a1': 'K1',
    
    # K2
    'k2_black_panther_mbt': 'K2',
    
    # ========== INDIAN TANKS ==========
    # Arjun family
    'arjun': 'Arjun',
    'arjun_mk2': 'Arjun',
    
    # ========== TURKISH TANKS ==========
    # Altay
    'altay': 'Altay',
    
    # ========== UKRAINIAN TANKS ==========
    # Oplot family
    'oplot': 'Oplot',
    'oplot_m': 'Oplot',
    
    # T84 family
    't84': 'T84',
    't84_yatagan': 'T84',
    'btmp_84': 'T84',
    
    # ========== POLISH TANKS ==========
    # PT91
    'pt91_twardy': 'PT91',
    
    # ========== IRANIAN TANKS ==========
    # Zulfiqar family
    'zulfiqar_1': 'Zulfiqar',
    'zulfiqar_2': 'Zulfiqar',
    'zulfiqar_3': 'Zulfiqar',
    
    # Karrar
    'karrar': 'Karrar',
    'sabalan': 'Karrar',  # Related Iranian tank
    
    # ========== PAKISTANI TANKS ==========
    # Al Khalid
    'al_khalid': 'AlKhalid',
    
    # ========== YUGOSLAV/SERBIAN TANKS ==========
    # M84 family
    'm84': 'M84',
    'm84ab1': 'M84',
    'm90_vihor': 'M84',  # Yugoslav tank
    'm95_degman': 'M84',  # Croatian tank based on M84
    
    # ========== ITALIAN TANKS ==========
    # Ariete
    'ariete': 'Ariete',
    'of_40': 'Ariete',  # Italian export tank
    
    # ========== BRAZILIAN TANKS ==========
    # Osorio
    'osorio': 'Osorio',
    
    # ========== POLISH TANKS ==========
    # PL-01
    'pl_01': 'PL01',
    
    # ========== JORDANIAN TANKS ==========
    # Revolution
    'revolution': 'Revolution',
    
    # ========== ARGENTINE TANKS ==========
    # TAM
    'tam': 'TAM',
    'mb3_tamoyo': 'TAM',
    
    # ========== SWEDISH TANKS ==========
    # CV90 family
    'cv90105': 'CV90',
    'cv90120t': 'CV90',
    'ikv_91': 'CV90',
    
    # ========== RUSSIAN LIGHT TANKS ==========
    # Sprut
    'sprut_sd': 'Sprut',
    'sprut_sdm1': 'Sprut',
    
    # ========== OTHER/MISC ==========
    # Light tanks and others (grouped)
    'pt76': 'Type62',  # Soviet light tank, similar to Type 62
    'pt_16': 'Type62',
    'm551_sheridan': 'Type62',  # American light tank
    'fv101_scorpion': 'Type62',  # British light tank
    'marder_light_tank': 'Type62',
    'sk105_kurassier': 'Type62',  # Austrian light tank
    'ztq_15': 'Type62',  # Chinese light tank
    'zbd_2000_light_tank': 'Type62',
    'k21_105': 'Type62',
    'k21_with_xc8': 'Type62',
    'jaguar': 'Type62',
    'anders': 'Type62',  # Swedish light tank
    'mars_15': 'Type62',
    'gl5': 'Type62',
    'drozd': 'Type62',
    'expeditionary_tank': 'Type62',
    'tank_ex': 'Type62',
    'tank_technology_demonstrator': 'Type62',
    'lince': 'Type62',
    'vfm_5': 'Type62',
    'vickers_mk3': 'Type62',
    'vickers_mk4': 'Type62',
    'vickers_mk7': 'Type62',
    'm8_buford': 'Type62',
    'm1985': 'Type62',
    'm2002': 'Type62',
    'super_m48': 'Type62',
    'nkpz': 'Type62',
    'tm_800': 'Type62',
    'tosan': 'Type62',
    'tr85m1': 'Type62',
    'st2': 'Type62',
    't95': 'Type62',
    'tk_x': 'Type62',
    'mbt_3000': 'Type62',
    'unidentified_north_korean_mbt': 'Type62',
    'kaplan': 'Type62',
}

# Train/Test split ratio
TEST_SPLIT = 0.2
RANDOM_SEED = 42


def collect_images():
    """Collect all images and organize by class"""
    class_images = defaultdict(list)
    
    for folder_name in os.listdir(DATA_DIR):
        if folder_name in CLASS_MAPPING:
            class_name = CLASS_MAPPING[folder_name]
            source_folder = os.path.join(DATA_DIR, folder_name)
            
            if os.path.isdir(source_folder):
                for img_file in os.listdir(source_folder):
                    if img_file.lower().endswith(('.jpg', '.jpeg', '.png')):
                        src_path = os.path.join(source_folder, img_file)
                        class_images[class_name].append((src_path, folder_name, img_file))
    
    return class_images


def split_dataset(class_images, test_split=0.2, random_seed=42):
    """Split images into train and test sets"""
    random.seed(random_seed)
    
    train_images = defaultdict(list)
    test_images = defaultdict(list)
    
    for class_name, images in class_images.items():
        # Shuffle images
        random.shuffle(images)
        
        # Calculate split
        test_count = int(len(images) * test_split)
        train_count = len(images) - test_count
        
        # Ensure at least 1 image in test set if we have enough
        if len(images) > 5 and test_count == 0:
            test_count = 1
            train_count = len(images) - 1
        
        # Split
        test_images[class_name] = images[:test_count]
        train_images[class_name] = images[test_count:]
        
        print(f"{class_name}: {len(images)} total -> {train_count} train, {test_count} test")
    
    return train_images, test_images


def copy_images(image_dict, target_dir):
    """Copy images to target directory organized by class"""
    for class_name, images in image_dict.items():
        class_dir = os.path.join(target_dir, class_name)
        os.makedirs(class_dir, exist_ok=True)
        
        for src_path, folder_name, img_file in images:
            dest_path = os.path.join(class_dir, f"{folder_name}_{img_file}")
            shutil.copy2(src_path, dest_path)


def prepare_dataset():
    """Main function to prepare the dataset"""
    print("=" * 60)
    print("Tank Identifier AI - Dataset Preparation")
    print("=" * 60)
    
    # Check if data directory exists
    if not os.path.exists(DATA_DIR):
        print(f"Error: Data directory not found: {DATA_DIR}")
        return
    
    # Create output directories
    os.makedirs(TRAIN_DIR, exist_ok=True)
    os.makedirs(TEST_DIR, exist_ok=True)
    
    print(f"\nCollecting images from: {DATA_DIR}")
    class_images = collect_images()
    
    # Filter out classes with too few images (less than 3)
    filtered_classes = {}
    for class_name, images in class_images.items():
        if len(images) >= 3:  # Minimum 3 images per class
            filtered_classes[class_name] = images
        else:
            print(f"⚠ Skipping {class_name}: only {len(images)} images (minimum 3 required)")
    
    class_images = filtered_classes
    
    # Print statistics
    print(f"\nFound {len(class_images)} classes with sufficient data:")
    total_images = 0
    for class_name, images in sorted(class_images.items(), key=lambda x: len(x[1]), reverse=True):
        print(f"  {class_name}: {len(images)} images")
        total_images += len(images)
    print(f"\nTotal: {total_images} images across {len(class_images)} classes")
    
    # Split dataset
    print(f"\nSplitting dataset (train: {1-TEST_SPLIT:.1%}, test: {TEST_SPLIT:.1%})...")
    train_images, test_images = split_dataset(class_images, TEST_SPLIT, RANDOM_SEED)
    
    # Copy train images
    print(f"\nCopying train images to: {TRAIN_DIR}")
    copy_images(train_images, TRAIN_DIR)
    
    # Copy test images
    print(f"Copying test images to: {TEST_DIR}")
    copy_images(test_images, TEST_DIR)
    
    print("\n" + "=" * 60)
    print("Dataset preparation complete!")
    print("=" * 60)
    print(f"\nTrain dataset: {TRAIN_DIR}")
    print(f"Test dataset: {TEST_DIR}")
    print(f"\nClasses: {len(class_images)}")
    print(f"Total images: {total_images}")
    print(f"\nYou can now use these directories for training:")
    print(f"  train_dataset = datasets.ImageFolder(root='{TRAIN_DIR}', ...)")
    print(f"  test_dataset = datasets.ImageFolder(root='{TEST_DIR}', ...)")


if __name__ == "__main__":
    prepare_dataset()
