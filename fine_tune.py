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



print("\nLoading previously trained model...")



model = keras.models.load_model("models/best_model_v1.keras")

print("\nPreparing model for fine-tuning...")

print("\nPreparing model for fine-tuning...")

# Get the EfficientNet backbone
base_model = model.get_layer("efficientnetb0")

# Unfreeze the backbone
base_model.trainable = True

# Freeze all EfficientNet layers except the last 30
for layer in base_model.layers[:-30]:
    layer.trainable = False

# Keep BatchNormalization layers frozen
for layer in base_model.layers:
    if isinstance(layer, tf.keras.layers.BatchNormalization):
        layer.trainable = False

print("Fine-tuning enabled on the last 30 EfficientNet layers.")

print("Model loaded successfully!")

print("\nModel Summary:\n")

model.summary()

# ==========================================

# COMPILE MODEL

# ==========================================



model.compile(



    optimizer=Adam(

        learning_rate=1e-5

    ),



    loss="sparse_categorical_crossentropy",



    metrics=["accuracy"]



)



print("\nModel Recompiled for Fine-Tuning!")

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



    "models/best_model_v2.keras",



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



    epochs=5,



    callbacks=[

        early_stopping,

        reduce_lr,

        checkpoint

    ]



)



print("\nTraining Completed Successfully!")