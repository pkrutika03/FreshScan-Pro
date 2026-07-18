import tensorflow as tf
from tensorflow import keras
import numpy as np
from food_info import food_info

print("=" * 55)
print("        FreshScan AI Prediction Engine")
print("=" * 55)

# ==========================================
# LOAD TRAINED MODEL
# ==========================================

print("\nLoading AI Model...")

model = keras.models.load_model("models/best_model.keras")

print("✅ AI Model Loaded Successfully!")

# ==========================================
# LOAD CLASS NAMES
# ==========================================

class_dataset = tf.keras.utils.image_dataset_from_directory(
    "dataset/processed/train",
    image_size=(224, 224),
    batch_size=32,
    shuffle=False
)

class_names = class_dataset.class_names

print("\nClasses Loaded Successfully!")

print(class_names)

# ==========================================
# GET IMAGE PATH
# ==========================================

print("\n" + "=" * 55)

image_path = input("Enter image path : ")

print("\nSelected Image:")
print(image_path)

# ==========================================
# LOAD IMAGE
# ==========================================

image = keras.utils.load_img(
    image_path,
    target_size=(224, 224)
)

print("\n✅ Image Loaded Successfully!")

# Convert image to NumPy array
image_array = keras.utils.img_to_array(image)

print("✅ Image converted to array!")
print("Shape :", image_array.shape)

# Add batch dimension
image_array = np.expand_dims(image_array, axis=0)

print("New Shape :", image_array.shape)

# ==========================================
# MAKE PREDICTION
# ==========================================

prediction = model.predict(image_array)

print("\n✅ Prediction Completed!")

print("Prediction Shape :", prediction.shape)

# ==========================================
# GET PREDICTED CLASS
# ==========================================

predicted_index = np.argmax(prediction)

confidence = np.max(prediction)

predicted_class = class_names[predicted_index]

# ==========================================
# CREATE FRESHSCAN REPORT
# ==========================================

fruit, condition = predicted_class.split("_")
details = food_info[fruit][condition]

storage = details["storage"]
storage_location = details["storage_location"]
ideal_temperature = details["ideal_temperature"]
shelf_life = details["shelf_life"]
food_safety = details["food_safety"]
recommended_action = details["recommended_action"]
freshness_score = details["freshness_score"]
nutrition = details["nutrition"]
best_use = details["best_use"]
explanation = details["ai_explanation"]

print("\n" + "=" * 55)
print("🍎 FreshScan Report")
print("=" * 55)

print(f"\nProduce             : {fruit.title()}")
print(f"Condition           : {condition.title()}")
print(f"Confidence          : {confidence*100:.2f}%")
print(f"Freshness Score     : {freshness_score}/100")

print(f"\nStorage Advice      : {storage}")
print(f"Storage Location    : {storage_location}")
print(f"Ideal Temperature   : {ideal_temperature}")
print(f"Shelf Life          : {shelf_life}")

print(f"\nFood Safety         : {food_safety}")
print(f"Recommended Action  : {recommended_action}")

print("\nNutrition:")
if nutrition:
    for item in nutrition:
        print(f"  • {item}")
else:
    print("  • Not applicable")

print("\nBest Uses:")
for item in best_use:
    print(f"  • {item}")

print("\nAI Explanation:")
print(explanation)

print("\n" + "=" * 55)
