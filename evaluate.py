import tensorflow as tf
from tensorflow import keras

print("=" * 50)
print("FreshScan AI Model Evaluation")
print("=" * 50)

# Load trained model
model = keras.models.load_model("models/best_model.keras")

print("\nModel Loaded Successfully!")

# Load test dataset
test_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/processed/test",
    image_size=(224, 224),
    batch_size=32,
    shuffle=False
)

print("\nTest Dataset Loaded!")

# Evaluate model
loss, accuracy = model.evaluate(test_dataset)

print("\n" + "=" * 50)
print("FINAL TEST RESULTS")
print("=" * 50)

print(f"Test Accuracy : {accuracy*100:.2f}%")
print(f"Test Loss     : {loss:.4f}")