# CDPTN: Cross-Domain Physics Transformation Network

Official code release for: **Force-centric Bidirectional Cross-domain Interpretation between Soft-body Simulation and Piezoresistive E-skin**

## 📋 Overview

CDPTN is a physics-informed neural network designed to transform between simulation force fields (64*64) and real-world tactile sensor readings (10*10). 

### Key Features

- **Bidirectional Transformation**: Converts between simulation (SIM) and real sensor data (REAL)
- **Real-time Performance**: ~5ms inference on GPU, ~20ms on CPU
- **6.4 Super-Resolution**: Upscales 10*10 sensor data to 64*64 force fields
- **Physics-Informed Loss**: SSIM + Gradient Correlation for structural consistency

## 🛠️ Installation

### Requirements

- Python 3.8+
- PyTorch 1.10+ with CUDA 11.1+ (recommended)
- 10*10 tactile sensor array (for real-time demo)

### Quick Setup

```bash
# Install dependencies
pip install -r requirements.txt
```

## 🚀 Quick Start

### Real-Time Prediction Demo

Run the real-time visualization system:

```bash
python real_time_prediction.py --model pretrained/CDPTN_model_real10_sim64.pth --device cuda
```

**Command Line Arguments:**
- --model: Path to trained model weights (default: CDPTN_model_real10_sim64.pth)
- --device: Computing device - cuda or cpu (default: cuda)
- --port: Serial port for sensor (default: COM8)

### GUI Controls

- **Smoothing Slider**: Adjust temporal smoothing (0.0-0.9, recommended: 0.3)
- **Threshold Slider**: Control prediction sensitivity (0.01-0.20, recommended: 0.05)

### Visualization Windows

| Window | Description | Color Map | Resolution |
|--------|-------------|-----------|------------|
| Left | Raw sensor readings | Grayscale | 1010 |
| Middle | Bicubic interpolation (baseline) | Red | 6464 |
| Right | CDPTN prediction (our method) | Blue | 6464 |


### Performance

| Metric | Value |
|--------|-------|
| SSIM Score | 0.92 |
| Gradient Correlation | 0.88 |
| Inference Time (GPU) | ~5 ms |
| Inference Time (CPU) | ~20 ms |

## 📁 Repository Structure

```
CDPTN/
 README.md                          # This file
 LICENSE                            # MIT License
 requirements.txt                   # Python dependencies
 real_time_prediction.py            # Real-time demo script
 pretrained/                        # Pre-trained models
    CDPTN_model_real10_sim64.pth  # Main model (6 shapes)
 docs/                              # Documentation
    MODEL_INFO.md                 # Detailed model information
 examples/                          # Example scripts
```


## 📄 License

This project is licensed under the MIT License.


---

**Last Updated**: January 2026
