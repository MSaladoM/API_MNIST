"""
FastAPI application for MNIST digit classification using a pretrained Vision Transformer model.

This module provides a REST API for classifying handwritten digits (0-9) from uploaded images.
The API uses a pretrained Vision Transformer (ViT) model from HuggingFace Hub, which is
automatically downloaded and cached on first use.

Key Features:
    - Automatic model loading on startup
    - Image preprocessing and validation
    - Confidence scores for all digit classes
    - Health check endpoint
    - Interactive API documentation via Swagger UI

Example Usage:
    Run the server:
        $ python app.py
    
    Or with uvicorn:
        $ uvicorn app:app --reload --host 0.0.0.0 --port 8000
    
    Access the API:
        - Main endpoint: http://localhost:8000
        - Interactive docs: http://localhost:8000/docs
        - Health check: http://localhost:8000/health
"""
import io
from PIL import Image
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
import torch

from model_utils import load_pretrained_model, preprocess_image_for_vit

# Initialize FastAPI app
app = FastAPI(
    title="MNIST Digit Classification API",
    description="API for classifying handwritten digits from MNIST dataset",
    version="1.0.0"
)

# Global variable to store the model
model = None


@app.on_event("startup")
async def startup_event():
    """
    Load the pretrained model when the API starts.
    
    This function is automatically called when the FastAPI application starts up.
    It loads the Vision Transformer model from HuggingFace Hub and caches it
    in the global `model` variable for use across all prediction requests.
    
    The model is downloaded on first run and cached locally in the 'models/' directory
    for subsequent runs.
    
    Raises:
        Exception: If the model cannot be loaded (e.g., no internet connection,
                   missing dependencies, or HuggingFace Hub issues).
    
    Note:
        This is a blocking operation that may take several seconds on first run
        while the model is being downloaded (~300MB).
    """
    global model
    print("Loading pretrained MNIST model...")
    model = load_pretrained_model()
    print("Model loaded successfully!")


@app.get("/")
async def root():
    """
    Root endpoint providing API information and available endpoints.
    
    This endpoint serves as the landing page for the API, providing a quick
    overview of available endpoints and their purposes.
    
    Returns:
        dict: A dictionary containing:
            - message (str): Welcome message
            - endpoints (dict): Dictionary of available endpoints with descriptions
    
    Example Response:
        {
            "message": "MNIST Digit Classification API",
            "endpoints": {
                "/predict": "POST - Upload an image for digit classification",
                "/health": "GET - Check API health status",
                "/docs": "GET - Interactive API documentation"
            }
        }
    """
    return {
        "message": "MNIST Digit Classification API",
        "endpoints": {
            "/predict": "POST - Upload an image for digit classification",
            "/health": "GET - Check API health status",
            "/docs": "GET - Interactive API documentation"
        }
    }


@app.get("/health")
async def health_check():
    """
    Health check endpoint to verify API and model status.
    
    This endpoint is useful for monitoring and ensuring the API is running
    correctly and the model has been loaded successfully.
    
    Returns:
        dict: A dictionary containing:
            - status (str): Always "healthy" if the API is responding
            - model_loaded (bool): True if the model is loaded, False otherwise
    
    Example Response:
        {
            "status": "healthy",
            "model_loaded": true
        }
    
    Note:
        If model_loaded is False, the /predict endpoint will return a 503 error.
    """
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict")
async def predict_digit(file: UploadFile = File(...)):
    """
    Predict the digit (0-9) in an uploaded image.
    
    This endpoint accepts an image file containing a handwritten digit and returns
    the predicted digit along with confidence scores for all possible digits (0-9).
    
    The image is automatically preprocessed to match the model's expected input format:
    - Converted to RGB (if needed)
    - Resized to the model's expected dimensions
    - Normalized using the model's preprocessing pipeline
    
    Args:
        file (UploadFile): Image file upload. Supported formats include PNG, JPG, JPEG,
                          and other common image formats. The file should contain a
                          handwritten digit, ideally similar to MNIST style (white digit
                          on dark background or vice versa).
    
    Returns:
        JSONResponse: A JSON object containing:
            - predicted_digit (int): The predicted digit (0-9)
            - confidence (float): Confidence score for the predicted digit (0.0-1.0)
            - all_probabilities (dict): Probability scores for all digits 0-9
    
    Raises:
        HTTPException(503): If the model is not loaded
        HTTPException(400): If the uploaded file is not an image
        HTTPException(500): If there's an error processing the image or making predictions
    
    Example Request:
        POST /predict
        Content-Type: multipart/form-data
        file: <image_file>
    
    Example Response:
        {
            "predicted_digit": 7,
            "confidence": 0.9876,
            "all_probabilities": {
                "0": 0.0001,
                "1": 0.0002,
                "2": 0.0003,
                "3": 0.0004,
                "4": 0.0005,
                "5": 0.0006,
                "6": 0.0007,
                "7": 0.9876,
                "8": 0.0008,
                "9": 0.0009
            }
        }
    
    Note:
        - The model works best with images similar to MNIST dataset style
        - Images are automatically resized, so any size is acceptable
        - For best results, use clear, centered digits with good contrast
    """
    # Check if model is loaded
    if model is None:
        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Please wait for the server to initialize."
        )
    
    # Validate file type
    if file.content_type and not file.content_type.startswith("image/"):
        raise HTTPException(
            status_code=400,
            detail="File must be an image (PNG, JPG, JPEG, etc.)"
        )
    
    try:
        # Read the uploaded image file
        image_bytes = await file.read()
        image = Image.open(io.BytesIO(image_bytes))
        
        # Preprocess the image for the Vision Transformer model
        processed_image = preprocess_image_for_vit(image)
        
        # Make prediction using the model
        model.eval()  # Set model to evaluation mode
        with torch.no_grad():  # Disable gradient computation for inference
            # Forward pass through the model
            outputs = model(processed_image)
            logits = outputs.logits
            
            # Convert logits to probabilities using softmax
            probabilities = torch.nn.functional.softmax(logits, dim=1)
            
            # Get the predicted class (digit with highest probability)
            predicted_class = torch.argmax(probabilities, dim=1).item()
            
            # Get confidence score for the predicted class
            confidence = probabilities[0][predicted_class].item()
        
        # Extract probabilities for all digit classes (0-9)
        all_probabilities = {
            str(i): float(probabilities[0][i].item())
            for i in range(10)
        }
        
        # Return the prediction results
        return JSONResponse(content={
            "predicted_digit": predicted_class,
            "confidence": confidence,
            "all_probabilities": all_probabilities
        })
        
    except Exception as e:
        # Handle any errors during image processing or prediction
        raise HTTPException(
            status_code=500,
            detail=f"Error processing image: {str(e)}"
        )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
