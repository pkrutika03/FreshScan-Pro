import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from tensorflow.keras.applications import EfficientNetB0
from tensorflow.keras.models import Model
from tensorflow.keras.layers import (
    GlobalAveragePooling2D,
    Dropout,
    Dense
)
from tensorflow.keras import Sequential
from tensorflow.keras.callbacks import (
    EarlyStopping,
    ReduceLROnPlateau,
    ModelCheckpoint
)

from tensorflow.keras.optimizers import Adam
from tensorflow.keras.applications.efficientnet import preprocess_input

print("=" * 60)
print("        FreshScan AI Training Pipeline")
print("=" * 60)

# ==========================================
# DATASET PATHS
# ==========================================

TRAIN_PATH = "dataset/processed/train"
VALIDATION_PATH = "dataset/processed/validation"
TEST_PATH = "dataset/processed/test"

print("\nTraining Dataset :", TRAIN_PATH)
print("Validation Dataset :", VALIDATION_PATH)
print("Test Dataset :", TEST_PATH)

print("\nChecking Dataset...")

print("Train Exists      :", tf.io.gfile.exists(TRAIN_PATH))
print("Validation Exists :", tf.io.gfile.exists(VALIDATION_PATH))
print("Test Exists       :", tf.io.gfile.exists(TEST_PATH))

# ==========================================
# LOAD DATASETS
# ==========================================

IMAGE_SIZE = (224, 224)
BATCH_SIZE = 32

train_dataset = tf.keras.utils.image_dataset_from_directory(
    TRAIN_PATH,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=True
)

validation_dataset = tf.keras.utils.image_dataset_from_directory(
    VALIDATION_PATH,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_dataset = tf.keras.utils.image_dataset_from_directory(
    TEST_PATH,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)
AUTOTUNE = tf.data.AUTOTUNE

train_dataset = train_dataset.prefetch(AUTOTUNE)

validation_dataset = validation_dataset.prefetch(AUTOTUNE)

test_dataset = test_dataset.prefetch(AUTOTUNE)
# ==========================================
# LOAD PRETRAINED MODEL
# ==========================================
# ==========================================
# DATA AUGMENTATION
# ==========================================

data_augmentation = Sequential([

    layers.RandomFlip("horizontal"),

    layers.RandomRotation(0.20),

    layers.RandomZoom(0.20),

    layers.RandomContrast(0.15),

    layers.RandomBrightness(0.15),

    layers.RandomTranslation(
        height_factor=0.10,
        width_factor=0.10
    )

])

print("\nData Augmentation Pipeline Created!")

base_model = EfficientNetB0(
    weights="imagenet",
    include_top=False,
    input_shape=(224, 224, 3)
)
base_model.trainable = False
# ==========================================
# BUILD CLASSIFICATION HEAD
# ==========================================
inputs = keras.Input(shape=(224,224,3))

x = data_augmentation(inputs)

x = preprocess_input(x)

x = base_model(x)

x = GlobalAveragePooling2D()(x)

x = Dropout(0.30)(x)

x = Dense(
    256,
    activation="relu"
)(x)

NUM_CLASSES = len(train_dataset.class_names)

output = Dense(
    NUM_CLASSES,
    activation="softmax"
)(x)

model = Model(
    inputs=inputs,
    outputs=output
)

print("\nClassification head created successfully!")
print("\nModel Summary:\n")

model.summary()
print("\nEfficientNetB0 loaded successfully!")
# ==========================================
# COMPILE MODEL
# ==========================================

model.compile(

    optimizer=Adam(
        learning_rate=0.0001
    ),

    loss="sparse_categorical_crossentropy",

    metrics=["accuracy"]

)

print("\nModel Compiled Successfully!")
# ==========================================
# CALLBACKS
# ==========================================

early_stopping = EarlyStopping(

    monitor="val_accuracy",

    patience=5,

    restore_best_weights=True

)

reduce_lr = ReduceLROnPlateau(

    monitor="val_loss",

    factor=0.2,

    patience=3,

    verbose=1

)

checkpoint = ModelCheckpoint(

    "best_model.keras",

    monitor="val_accuracy",

    save_best_only=True,

    verbose=1

)

print("\nCallbacks Created Successfully!")
# ==========================================
# TRAIN MODEL
# ==========================================

history = model.fit(

    train_dataset,

    validation_data=validation_dataset,

    epochs=20,

    callbacks=[
        early_stopping,
        reduce_lr,
        checkpoint
    ]

)

print("\nTraining Completed Successfully!")