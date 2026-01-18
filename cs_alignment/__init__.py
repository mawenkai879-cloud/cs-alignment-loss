"""
CS Alignment Loss - Cauchy-Schwarz Divergence for Image-Text Alignment

A PyTorch implementation of distributional alignment loss based on 
Cauchy-Schwarz divergence with Kernel Density Estimation.

Author: MWK
License: MIT
"""

from .cs_alignment_loss import CSAlignmentLoss, CSInfoNCELoss

__version__ = "1.0.0"
__author__ = "MWK"

__all__ = [
    "CSAlignmentLoss",
    "CSInfoNCELoss",
]
