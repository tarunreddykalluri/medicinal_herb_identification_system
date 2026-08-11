import numpy as np
import os
from tensorflow.keras.models import load_model
from tensorflow.keras.preprocessing import image

# Load the trained model
model = load_model(r"C:\Users\its me tarun reddy\Identification-of-Ayurvedic-Medical-Plants-by-DL\major_project_26_3\Models\resnet_model.h5")  # Replace with your actual model file name

# Define the target image size (should match the input size used during training)
IMAGE_SIZE = (224, 224)  # Update if your model expects a different size

# Define class labels (Modify this based on your trained model's classes)
class_labels = ["Aloe Vera", "Neem", "Tulsi", "Mint", "Ashwagandha"]  

# Function to preprocess images before prediction
def preprocess_image(img_path):
    img = image.load_img(img_path, target_size=IMAGE_SIZE)  # Load and resize image
    img_array = image.img_to_array(img)  # Convert to numpy array
    img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension
    img_array /= 255.0  # Normalize
    return img_array

# Function to predict plant type from an image
def predict_plant(img_path):
    img_array = preprocess_image(img_path)
    predictions = model.predict(img_array)  # Get predictions
    predicted_class = class_labels[np.argmax(predictions)]  # Get class with highest probability
    confidence = np.max(predictions)  # Get confidence score
    print(f"Image: {img_path} -> Predicted Plant: {predicted_class} (Confidence: {confidence:.2f})")

# Predict for a single image
img_path = "test_image.jpg"  # Replace with your image path
predict_plant(img_path)

# Predict for multiple images in a folder
image_folder = "test_images/"  # Replace with your folder path
for img_name in os.listdir(image_folder):
    img_path = os.path.join(image_folder, img_name)
    predict_plant(img_path)
