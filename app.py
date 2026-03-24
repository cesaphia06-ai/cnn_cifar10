import streamlit as st
import numpy as np
import tensorflow as tf
from PIL import Image

# Load the pre-trained model
model = tf.keras.models.load_model('cifar_model.keras')

# Define the class names for CIFAR-10
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer',
'dog', 'frog', 'horse', 'ship', 'truck']

st.title('CIFAR-10 Image Classification')
st.write('Upload an image to classify it into one of the CIFAR-10 categories.') 

# File uploader for image input
uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    # Open the image file
    image = Image.open(uploaded_file)
    
    # Display the uploaded image
    st.image(image, caption='Uploaded Image', use_column_width=True)
    
    # Preprocess the image for the model
    image = image.resize((32, 32))  # Resize to 32x32 pixels
    image = np.array(image) / 255.0  # Normalize pixel values
    image = np.expand_dims(image, axis=0)  # Add batch dimension
    
    # Make a prediction using the model
    predictions = model.predict(image)
    predicted_class = class_names[np.argmax(predictions)]
    
    st.write(f'Predicted Class: {predicted_class}')
    st.write(f'Prediction Confidence: {np.max(predictions):.2f}')
    

     