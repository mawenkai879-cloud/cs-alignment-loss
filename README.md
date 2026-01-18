# CS Alignment Loss

**Cauchy-Schwarz Divergence for Image-Text Distributional Alignment**

A PyTorch implementation of distributional alignment loss based on Cauchy-Schwarz (CS) divergence with Kernel Density Estimation (KDE). This module provides a plug-and-play loss function for vision-language models.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-ee4c2c.svg)](https://pytorch.org/)

## 🎯 Features

- **Distributional Alignment**: Measures distance between image and text feature distributions using KDE
- **Unpaired Data Support**: Works with different numbers of images and texts (M ≠ N)
- **Token-Level Alignment**: Supports fine-grained alignment with 3D tensors (B, T, D)
- **Numerical Stability**: Uses `logsumexp` and automatic L2 normalization
- **Flexible Integration**: Standalone or combined with InfoNCE loss
- **Plug-and-Play**: Easy integration into existing vision-language training pipelines

## 📐 Mathematical Formula

The CS Divergence Loss is defined as:

```
L_CS = log(1/M² ∑_{i,j} K(x_i, x_j)) + log(1/N² ∑_{i,j} K(y_i, y_j)) - 2*log(1/(M*N) ∑_{i,j} K(x_i, y_j))
```

Where:
- **K(u,v) = exp(-||u-v||²/(2σ²))** is the Gaussian kernel
- **x** are image features (M samples)
- **y** are text features (N samples)
- **σ** is the kernel bandwidth (default: 1.0)

## 🚀 Installation

```bash
# Clone the repository
git clone https://github.com/mawenkai879-cloud/cs-alignment-loss.git
cd cs-alignment-loss

# Install dependencies
pip install torch torchvision

# Install the package
pip install -e .
```

## 💡 Quick Start

### Basic Usage

```python
import torch
from cs_alignment import CSAlignmentLoss

# Create loss function
loss_fn = CSAlignmentLoss(sigma=1.0)

# Prepare features
image_features = torch.randn(32, 512)  # 32 images, 512-dim
text_features = torch.randn(48, 512)   # 48 texts, 512-dim (unpaired!)

# Compute loss
cs_loss = loss_fn(image_features, text_features)
print(f"CS Loss: {cs_loss.item():.6f}")
```

### Combined CS + InfoNCE Loss

```python
from cs_alignment import CSInfoNCELoss

# Create combined loss
loss_fn = CSInfoNCELoss(
    sigma=1.0,
    temperature=0.07,
    cs_weight=1.0,
    infonce_weight=1.0
)

# Paired data required for InfoNCE
image_features = torch.randn(32, 512)
text_features = torch.randn(32, 512)

# Compute combined loss
total_loss, cs_loss, infonce_loss = loss_fn(image_features, text_features)
print(f"Total: {total_loss.item():.4f}, CS: {cs_loss.item():.4f}, InfoNCE: {infonce_loss.item():.4f}")
```

### Token-Level Alignment

```python
# Enable token-level mode
loss_fn = CSAlignmentLoss(sigma=1.0, token_level=True)

# 3D features: (batch, tokens, dim)
image_tokens = torch.randn(8, 49, 512)  # 8 images, 49 patches each
text_tokens = torch.randn(8, 77, 512)   # 8 texts, 77 tokens each

# Compute token-level CS divergence
cs_loss = loss_fn(image_tokens, text_tokens)
```

## 🔧 API Reference

### CSAlignmentLoss

```python
CSAlignmentLoss(
    sigma=1.0,              # Kernel bandwidth
    trainable_sigma=False,  # Whether sigma is trainable
    epsilon=1e-8,           # Numerical stability constant
    token_level=False       # Enable token-level alignment
)
```

**Input:**
- `image_features`: Tensor of shape `(M, D)` or `(B, T, D)`
- `text_features`: Tensor of shape `(N, D)` or `(B, T, D)`

**Output:**
- `cs_loss`: Scalar tensor

### CSInfoNCELoss

```python
CSInfoNCELoss(
    sigma=1.0,              # Kernel bandwidth for CS
    temperature=0.07,       # Temperature for InfoNCE
    cs_weight=1.0,          # Weight for CS term
    infonce_weight=1.0,     # Weight for InfoNCE term
    epsilon=1e-8            # Numerical stability
)
```

**Input:**
- `image_features`: Tensor of shape `(B, D)`
- `text_features`: Tensor of shape `(B, D)` (must be paired)

**Output:**
- `total_loss`: Combined loss
- `cs_loss`: CS divergence component
- `infonce_loss`: InfoNCE component

## 📊 Integration Examples

### With CLIP/FLAIR Models

```python
import torch.nn as nn
from cs_alignment import CSAlignmentLoss

class MyVisionLanguageModel(nn.Module):
    def __init__(self):
        super().__init__()
        # Your model architecture
        self.cs_loss_fn = CSAlignmentLoss(sigma=1.0)
    
    def forward(self, images, texts):
        # Extract features
        image_features = self.encode_image(images)
        text_features = self.encode_text(texts)
        
        # Compute CS alignment loss
        cs_loss = self.cs_loss_fn(image_features, text_features)
        
        return cs_loss
```

### With HarMA Adapters

```python
from cs_alignment import CSAlignmentLoss

# In your training loop
criterion = CSAlignmentLoss(sigma=1.0)

for images, texts in dataloader:
    # Forward pass with HarMA adapters
    harma_image_features = model.encode_image_with_harma(images)
    harma_text_features = model.encode_text_with_harma(texts)
    
    # Compute CS loss on adapter-enhanced features
    cs_loss = criterion(harma_image_features, harma_text_features)
    
    # Combine with other losses
    total_loss = base_loss + 0.3 * cs_loss
    total_loss.backward()
```

## 🧪 Testing

Run the comprehensive test suite:

```bash
cd tests
python test_cs_alignment_loss.py
```

Expected output:
```
============================================================
CS Alignment Loss - Comprehensive Test Suite
============================================================

[Test 1] Basic Functionality (Paired Data)
  Image: torch.Size([32, 512]), Text: torch.Size([32, 512])
  CS Loss: 0.056433
  ✓ Passed

[Test 2] Unpaired Data (M ≠ N)
  Image: torch.Size([32, 512]), Text: torch.Size([48, 512])
  CS Loss: 0.045785
  ✓ Passed

...

✅ ALL TESTS PASSED!
```

## 📈 Performance

Benchmark on different batch sizes (512-dim features):

| Batch Size | Time per Iteration |
|------------|-------------------|
| 16         | 1.2 ms            |
| 32         | 2.4 ms            |
| 64         | 4.8 ms            |
| 128        | 9.6 ms            |

## 🔬 Use Cases

1. **Vision-Language Pretraining**: Add distributional alignment to CLIP-style models
2. **Fine-Grained Retrieval**: Improve image-text matching with KDE-based alignment
3. **Adapter Fine-Tuning**: Regularize adapter training with CS divergence
4. **Cross-Modal Learning**: Align features from different modalities

## 📝 Citation

If you use this code in your research, please cite:

```bibtex
@software{cs_alignment_loss2024,
  title={CS Alignment Loss: Cauchy-Schwarz Divergence for Image-Text Alignment},
  author={MWK},
  year={2024},
  url={https://github.com/mawenkai879-cloud/cs-alignment-loss}
}
```

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- Inspired by the CSD repository: [JiahaoZhang666/CSD](https://github.com/JiahaoZhang666/CSD)
- Built for integration with FLAIR and HarMA adapters

## 📧 Contact

- Author: MWK
- Email: mawenkai879@gmail.com
- GitHub: [@mawenkai879-cloud](https://github.com/mawenkai879-cloud)

---

**Star ⭐ this repo if you find it useful!**
