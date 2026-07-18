import os
from shlex import split
import shutil
import random

# ==========================
# PROJECT CONFIGURATION
# ==========================

# Original Dataset Path
DATASET_PATH = "dataset/original/Unified_Dataset"

# Processed Dataset Path
OUTPUT_PATH = "dataset/processed"

# Dataset Split Ratio
TRAIN_RATIO = 0.70
VALIDATION_RATIO = 0.15
TEST_RATIO = 0.15

# Random Seed (ensures reproducible splits)
RANDOM_SEED = 42

# Shuffle images in the same way every time
random.seed(RANDOM_SEED)

print("=" * 60)
print("        FreshScan AI Dataset Splitter")
print("=" * 60)

# ==========================================
# CREATE OUTPUT FOLDER STRUCTURE
# ==========================================

def create_output_folders():

    # Get all fruit/vegetable categories
    categories = os.listdir(DATASET_PATH)

    # Dataset splits
    splits = ["train", "validation", "test"]

    # Fresh / Rotten
    conditions = ["fresh", "rotten"]

    for split in splits:

        for category in categories:

            for condition in conditions:

                folder_name = f"{category}_{condition}"

                folder_path = os.path.join(
                                OUTPUT_PATH,
                                split,
                                folder_name
        )

                os.makedirs(folder_path, exist_ok=True)

    print("\n✅ Output folders created successfully!")

# ==========================================
# SPLIT A SINGLE FOLDER
# ==========================================

def split_single_folder(source_folder, train_folder,
                        validation_folder, test_folder):

    # Get all image filenames
    images = os.listdir(source_folder)

    # Shuffle images randomly
    random.shuffle(images)

    # Total images
    total_images = len(images)

    # Calculate split sizes
    train_count = int(total_images * TRAIN_RATIO)
    validation_count = int(total_images * VALIDATION_RATIO)

    # Split the image list
    train_images = images[:train_count]

    validation_images = images[
        train_count:train_count + validation_count
    ]

    test_images = images[
        train_count + validation_count:
    ]
        # Copy training images
    for image in train_images:
        shutil.copy(
            os.path.join(source_folder, image),
            os.path.join(train_folder, image)
        )

    # Copy validation images
    for image in validation_images:
        shutil.copy(
            os.path.join(source_folder, image),
            os.path.join(validation_folder, image)
        )

    # Copy test images
    for image in test_images:
        shutil.copy(
            os.path.join(source_folder, image),
            os.path.join(test_folder, image)
        )

    print(f"✔ Processed: {source_folder}")

# ==========================================
# SPLIT COMPLETE DATASET
# ==========================================

def split_complete_dataset():

    categories = os.listdir(DATASET_PATH)

    for category in categories:

        for condition in ["fresh", "rotten"]:

            source_folder = os.path.join(
                DATASET_PATH,
                category,
                condition
            )

            train_folder = os.path.join(
                            OUTPUT_PATH,
                            "train",
                            f"{category}_{condition}"
            )

            validation_folder = os.path.join(
                OUTPUT_PATH,
                "validation",
                 f"{category}_{condition}"
            )

            test_folder = os.path.join(
                OUTPUT_PATH,
                "test",
                f"{category}_{condition}"
            )

            split_single_folder(
                source_folder,
                train_folder,
                validation_folder,
                test_folder
            )

    print("\n🎉 Dataset Split Completed Successfully!")

create_output_folders()
split_complete_dataset()