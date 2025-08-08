import os
import io
import numpy as np
import tensorflow as tf
from tensorflow.keras.models import load_model
from PIL import Image
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse

# Initialize the FastAPI app
app = FastAPI()

# Define the path to your MNIST model and the class names
# You will need to replace 'cifar_model.keras' with the name of your MNIST model file
MODEL_PATH = 'mnist_cnn_model.keras'
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")

try:
    # Load the trained Keras model for MNIST
    model = load_model(MODEL_PATH)
except Exception as e:
    print(f"Error loading model: {e}")
    raise

# The core change: Update the class names for the MNIST dataset
# MNIST has 10 classes, one for each digit from 0 to 9.
class_names = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9']

# Preprocessing function for the image
# NOTE: MNIST models are typically trained on 28x28 grayscale images.
# This function resizes to 28x28 and converts to grayscale, which is a key difference from CIFAR-10.
def preprocess_image(image_bytes):
    """
    Preprocesses an image for the MNIST model.

    Args:
        image_bytes (bytes): The raw bytes of the image file.

    Returns:
        np.ndarray: The preprocessed image array, ready for model prediction.
    """
    image = Image.open(io.BytesIO(image_bytes)).convert('L')  # Convert to grayscale ('L')
    image = image.resize((28, 28)) # Resize to the standard MNIST size
    image_array = np.array(image) / 255.0  # Normalize to [0, 1]
    image_array = np.expand_dims(image_array, axis=0)  # Add a batch dimension
    image_array = np.expand_dims(image_array, axis=-1) # Add a channel dimension for Keras models
    return image_array

# The root endpoint for a welcome message
@app.get("/")
async def root():
    """
    A simple root endpoint to welcome users to the API.
    """
    return {"message": "Welcome to the MNIST digit classification API. Upload an image to get predictions."}

# The prediction endpoint
@app.post("/predict/")
async def predict(file: UploadFile = File(...)):
    """
    Receives an image file, preprocesses it, and returns the predicted class.

    Args:
        file (UploadFile): The image file to be classified.

    Returns:
        JSONResponse: A JSON object with the predicted class name.
    """
    try:
        # Read the contents of the uploaded file
        contents = await file.read()
        
        # Preprocess the image
        image_array = preprocess_image(contents)
        
        # Get predictions from the model
        predictions = model.predict(image_array)
        
        # Get the predicted class name using argmax
        predicted_class_index = np.argmax(predictions[0])
        predicted_class = class_names[predicted_class_index]
        
        # Return the prediction as a JSON response
        return JSONResponse(content={"class": predicted_class})
        
    except Exception as e:
        # Graceful error handling for invalid files or prediction issues
        return JSONResponse(content={"error": str(e)}, status_code=500)
# Run the FastAPI app using uvicorn
# To run this app, use the command: uvicorn main:app --reload