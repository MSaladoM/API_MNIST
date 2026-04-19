# MNIST Digit Classification API

A production-ready REST API for classifying handwritten digits (0-9) using a pretrained Vision Transformer model. Built with FastAPI and powered by HuggingFace's state-of-the-art models.

## 🌟 Overview

This API provides instant digit recognition from images using deep learning. Simply upload an image containing a handwritten digit, and the API returns:
- The predicted digit (0-9)
- Confidence score for the prediction
- Probability distribution across all digits

## ✨ Key Features

- **🚀 Fast & Efficient**: Optimized for quick predictions with minimal latency
- **🤖 Production-Ready Model**: Uses a pretrained Vision Transformer from HuggingFace
- **📦 Zero Training Required**: Model is pre-trained and ready to use
- **🔄 Automatic Setup**: Downloads and caches the model on first run
- **📊 Detailed Results**: Returns confidence scores for all 10 digit classes
- **📝 Interactive Docs**: Built-in Swagger UI for easy API exploration
- **🌐 Cross-Platform**: Works on Windows, macOS, and Linux
- **🧪 Test Suite Included**: Jupyter notebook with comprehensive testing examples

## 📋 Table of Contents

- [Quick Start](#-quick-start)
- [Project Structure](#-project-structure)
- [Installation](#-installation)
- [Running the API](#-running-the-api)
- [API Endpoints](#-api-endpoints)
- [Testing](#-testing)
- [Image Requirements](#-image-requirements)
- [Troubleshooting](#-troubleshooting)
- [Advanced Usage](#-advanced-usage)
- [Dependencies](#-dependencies)

## 🚀 Quick Start on Windows

After cloning repository, get up and running in 2 simple steps on a powershell terminal:

```powershell
# 1. Clone or download this repository
cd API_MNIST

# 2. Create a virtual environment and install dependencies
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt

# 3. Start the API server
python app.py
```

The API will be available at **http://localhost:8000**

Visit **http://localhost:8000/docs** for interactive documentation!

## 📁 Project Structure

```
API_MNIST/
├── app.py                 # Main FastAPI application
├── model_utils.py         # Model loading and image preprocessing
├── requirements.txt       # Python dependencies
├── README.md             # This file
├── test_api.ipynb        # Interactive testing notebook
├── .venv/                # Virtual environment (created during setup)
├── models/               # Model cache directory (auto-created)
└── data/                 # MNIST dataset cache (auto-created)
```

## 💻 Installation Step by Step (skip if app is already running)

### Prerequisites

- **Python 3.8 or higher** (Python 3.11 recommended)
- **pip** (Python package installer)
- **Internet connection** (for first-time model download)

### Step-by-Step Installation

#### 1. Verify Python Installation

```bash
python --version
```

If Python is not installed, download it from [python.org](https://www.python.org/downloads/)

#### 2. Create a Virtual Environment

A virtual environment keeps your project dependencies isolated.

**On macOS/Linux:**
```bash
python -m venv .venv
source .venv/bin/activate
```

**On Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**On Windows (PowerShell):**
```powershell
py -m venv .venv
.venv\scripts\activate
```

> **Note for PowerShell users**: If you get an execution policy error, run:
> ```powershell
> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
> ```

You'll know the virtual environment is activated when you see `(.venv)` in your terminal prompt.

#### 3. Install Dependencies

```powershell
pip install -r requirements.txt
```

This installs all required packages including FastAPI, PyTorch, and the HuggingFace Transformers library.

#### 4. First Run - Model Download

On first run, the API will automatically download the pretrained model (~300MB). This may take a few minutes depending on your internet connection. The model is cached locally, so subsequent runs will be much faster.

## 🏃 Running the API

### Start the Server

**Option 1: Direct Python execution**
```powershell
python app.py
```

**Option 2: Using uvicorn (with auto-reload for development)**
```bash
uvicorn app:app --reload --host 0.0.0.0 --port 8000
```

### Access the API

Once running, the API is available at:

- **Main API**: http://localhost:8000
- **Interactive Documentation (Swagger UI)**: http://localhost:8000/docs
- **Alternative Documentation (ReDoc)**: http://localhost:8000/redoc

### Stop the Server

Press `Ctrl+C` in the terminal to stop the server.

### Deactivate Virtual Environment

When you're done, deactivate the virtual environment (or kill the terminal):

```bash
deactivate
```

## 🔌 API Endpoints

### 1. Root Endpoint

**GET** `/`

Returns API information and available endpoints.

**Example Response:**
```json
{
  "message": "MNIST Digit Classification API",
  "endpoints": {
    "/predict": "POST - Upload an image for digit classification",
    "/health": "GET - Check API health status",
    "/docs": "GET - Interactive API documentation"
  }
}
```

### 2. Health Check

**GET** `/health`

Checks if the API and model are loaded correctly.

**Example Response:**
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

### 3. Predict Digit

**POST** `/predict`

Upload an image and receive digit prediction.

**Request:**
- Method: POST
- Content-Type: multipart/form-data
- Body: Image file (PNG, JPG, JPEG, etc.)

**Example Response:**
```json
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
```

## 🧪 Testing

### Using Interactive Documentation

The easiest way to test the API:

1. Open http://localhost:8000/docs in your browser
2. Click on the `/predict` endpoint
3. Click **"Try it out"**
4. Upload an image file
5. Click **"Execute"**
6. View the prediction results

### Using the Jupyter Notebook

A comprehensive test notebook (test_api.ipynb) is included with examples for:
- Health checks
- Single image predictions
- Batch testing
- Performance analysis
- Custom image creation

## 🖼️ Image Requirements

The API accepts various image formats and automatically preprocesses them:

- **Supported Formats**: PNG, JPG, JPEG, BMP, GIF, and other common formats
- **Content**: Should contain a single handwritten digit (0-9)
- **Size**: Any size (automatically resized to model requirements)
- **Color**: Grayscale or color (automatically converted)
- **Best Results**: Clear, centered digits with good contrast

**Tips for Best Accuracy:**
- Use images similar to MNIST style (white digit on dark background or vice versa)
- Ensure the digit is clearly visible and centered
- Avoid cluttered backgrounds
- Single digit per image

## 🔧 Troubleshooting

### Model Download Issues

**Problem**: Model fails to download automatically

**Solutions**:
1. Check your internet connection
2. Ensure you have at least 500MB of free disk space
3. Try running the API again (it will retry the download)
4. Check if a firewall is blocking HuggingFace Hub access

### Import Errors

**Problem**: `ModuleNotFoundError` or import errors

**Solutions**:
1. Ensure your virtual environment is activated (look for `(.venv)` in your prompt)
2. Reinstall dependencies:
   ```bash
   pip install --upgrade -r requirements.txt
   ```
3. Verify Python version is 3.8 or higher:
   ```bash
   python --version
   ```

### Port Already in Use

**Problem**: Error message about port 8000 being in use

**Solutions**:
1. Use a different port:
   ```bash
   uvicorn app:app --reload --host 0.0.0.0 --port 8001
   ```
2. Find and stop the process using port 8000:
   - **macOS/Linux**: `lsof -ti:8000 | xargs kill -9`
   - **Windows**: `netstat -ano | findstr :8000` then `taskkill /PID <PID> /F`

### Virtual Environment Activation Issues

**Problem**: Cannot activate virtual environment

**Solutions**:

**On Windows PowerShell** (execution policy error):
```powershell
Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser
```

**Alternative**: Use Command Prompt (cmd) instead of PowerShell - it doesn't have execution policy restrictions.

## 📦 Dependencies

Core dependencies and their purposes:

- **FastAPI** (0.104.1): Modern web framework for building APIs
- **Uvicorn** (0.24.0): ASGI server for running FastAPI
- **PyTorch** (2.1.0): Deep learning framework
- **Transformers** (4.35.0): HuggingFace library for pretrained models
- **Pillow** (10.1.0): Image processing library
- **NumPy** (1.24.3): Numerical computing

Testing dependencies:
- **Jupyter** (1.0.0): Interactive notebook environment
- **Matplotlib** (3.7.1): Plotting and visualization
- **Scikit-learn** (1.3.0): Machine learning utilities
- **Seaborn** (0.12.2): Statistical data visualization

## 📄 License

This project is provided as-is for educational and demonstration purposes.

## 📚 Additional Resources

- [FastAPI Documentation](https://fastapi.tiangolo.com/)
- [HuggingFace Transformers](https://huggingface.co/docs/transformers/)
- [MNIST Dataset](http://yann.lecun.com/exdb/mnist/)
- [Vision Transformer Paper](https://arxiv.org/abs/2010.11929)

## 💡 Tips for Success

1. **Always activate your virtual environment** before running the API
2. **Check the health endpoint** before making predictions
3. **Use the interactive docs** at `/docs` for easy testing
4. **Start with the Jupyter notebook** to understand the API workflow
5. **Monitor the terminal** for helpful error messages and logs

## 🎓 Learning Objectives

This project demonstrates:
- Building REST APIs with FastAPI
- Integrating pretrained ML models
- Image preprocessing for deep learning
- API documentation and testing
- Virtual environment management
- Production-ready code structure
