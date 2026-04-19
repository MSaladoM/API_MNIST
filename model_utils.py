"""
Model utilities for MNIST digit classification.

This module provides utilities for loading and preprocessing images for a pretrained
Vision Transformer (ViT) model from HuggingFace Hub. It handles:
    - Model downloading and caching
    - Image preprocessing for ViT models
    - Automatic format conversion (grayscale to RGB)
    - Model directory management

The module uses a global cache for the image processor to avoid repeated warnings
and improve performance across multiple predictions.

Key Functions:
    - load_pretrained_model(): Load the ViT model from HuggingFace
    - preprocess_image_for_vit(): Preprocess images for model input
    - get_model_dir(): Get the local model cache directory

Example:
    >>> from model_utils import load_pretrained_model, preprocess_image_for_vit
    >>> from PIL import Image
    >>>
    >>> # Load the model
    >>> model = load_pretrained_model()
    >>>
    >>> # Preprocess an image
    >>> image = Image.open("digit.png")
    >>> processed = preprocess_image_for_vit(image)
    >>>
    >>> # Make prediction
    >>> outputs = model(processed)
"""
import torch
import torchvision.transforms as transforms
from PIL import Image
from pathlib import Path
import warnings

# Suppress the image processor warning that occurs during model loading
warnings.filterwarnings("ignore", message="Could not find image processor class")

# Global cache for the image processor to avoid repeated initialization
_cached_processor = None


def get_model_dir():
    """
    Get the directory where models should be cached.
    
    Creates a 'models' directory in the current working directory if it doesn't exist.
    This directory is used by HuggingFace's transformers library to cache downloaded models.
    
    Returns:
        Path: A Path object pointing to the models directory.
    
    Example:
        >>> model_dir = get_model_dir()
        >>> print(model_dir)
        models
    
    Note:
        The directory is created automatically if it doesn't exist (mkdir with exist_ok=True).
    """
    model_dir = Path("models")
    model_dir.mkdir(exist_ok=True)
    return model_dir


def load_pretrained_model():
    """
    Load a pretrained Vision Transformer model for MNIST classification from HuggingFace Hub.
    
    This function downloads and loads a production-ready ViT model that has been fine-tuned
    on the MNIST dataset. The model is automatically cached locally after the first download,
    so subsequent loads are much faster.
    
    The model architecture is automatically loaded from HuggingFace, so no manual architecture
    definition is required. The model is set to evaluation mode before being returned.
    
    Returns:
        AutoModelForImageClassification: A pretrained ViT model ready for inference.
                                        The model outputs logits for 10 classes (digits 0-9).
    
    Raises:
        Exception: If the model cannot be loaded due to:
                  - No internet connection (on first download)
                  - Missing dependencies (transformers library)
                  - HuggingFace Hub connection issues
                  - Invalid model name or corrupted cache
    
    Example:
        >>> model = load_pretrained_model()
        Loading pretrained model: farleyknight-org-username/vit-base-mnist
        Model loaded successfully from HuggingFace!
        >>>
        >>> # Model is ready for inference
        >>> model.eval()
        >>> # Use with preprocessed images
    
    Note:
        - First run requires internet connection and may take 1-2 minutes
        - Model size is approximately 300MB
        - Cached in the 'models/' directory for future use
        - Model is automatically set to evaluation mode (model.eval())
    """
    try:
        from transformers import AutoModelForImageClassification
        
        # HuggingFace model identifier
        model_name = "farleyknight-org-username/vit-base-mnist"
        model_dir = get_model_dir()
        
        print(f"Loading pretrained model: {model_name}")
        
        # Load the model from HuggingFace Hub
        # The model will be downloaded on first use and cached locally
        model = AutoModelForImageClassification.from_pretrained(
            model_name,
            cache_dir=str(model_dir)
        )
        
        # Set model to evaluation mode (disables dropout, batch norm, etc.)
        model.eval()
        print("Model loaded successfully from HuggingFace!")
        return model
        
    except Exception as e:
        print(f"Error loading from HuggingFace: {e}")
        raise Exception(
            "Could not load pretrained model. Please check your internet connection "
            "and ensure the 'transformers' library is installed correctly."
        )


def preprocess_image_for_vit(image):
    """
    Preprocess an image for Vision Transformer (ViT) model input.
    
    This function handles the complete preprocessing pipeline required for the ViT model:
    1. Converts images to RGB format (ViT requires 3-channel input)
    2. Resizes to the model's expected dimensions
    3. Normalizes pixel values according to the model's training distribution
    4. Converts to PyTorch tensor format with batch dimension
    
    The function uses a cached image processor from HuggingFace to ensure consistent
    preprocessing and avoid repeated initialization overhead.
    
    Args:
        image (PIL.Image): A PIL Image object in any format (RGB, RGBA, L, etc.).
                          Can be any size - will be automatically resized.
    
    Returns:
        torch.Tensor: A preprocessed tensor with shape (1, 3, H, W) where:
                     - 1 is the batch dimension
                     - 3 is the number of channels (RGB)
                     - H, W are the model's expected height and width
                     Ready for direct input to the model.
    
    Example:
        >>> from PIL import Image
        >>> image = Image.open("digit.png")
        >>> processed = preprocess_image_for_vit(image)
        >>> print(processed.shape)
        torch.Size([1, 3, 224, 224])
        >>>
        >>> # Use with model
        >>> outputs = model(processed)
    
    Note:
        - Grayscale images are automatically converted to RGB
        - The processor is cached globally to improve performance
        - Falls back to manual preprocessing if the HuggingFace processor fails
        - Input images can be any size; they will be resized automatically
    """
    global _cached_processor
    
    from transformers import AutoImageProcessor
    
    try:
        # Initialize the image processor on first use (cached for subsequent calls)
        if _cached_processor is None:
            with warnings.catch_warnings():
                warnings.filterwarnings("ignore")
                _cached_processor = AutoImageProcessor.from_pretrained(
                    "farleyknight-org-username/vit-base-mnist",
                    cache_dir=str(get_model_dir())
                )
        
        # Convert to RGB if the image is in a different mode (e.g., grayscale, RGBA)
        # ViT models expect 3-channel RGB input
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Process the image using the HuggingFace processor
        # This handles resizing, normalization, and tensor conversion
        inputs = _cached_processor(images=image, return_tensors="pt")
        return inputs['pixel_values']
        
    except Exception as e:
        # Fallback preprocessing if the HuggingFace processor fails
        # This provides a basic but functional preprocessing pipeline
        print(f"Warning: Using fallback preprocessing due to error: {e}")
        transform = transforms.Compose([
            transforms.Resize((224, 224)),  # Standard ViT input size
            transforms.Grayscale(num_output_channels=3),  # Convert to 3 channels
            transforms.ToTensor(),  # Convert to tensor [0, 1]
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # Normalize
        ])
        
        processed = transform(image)
        processed = processed.unsqueeze(0)  # Add batch dimension
        return processed
