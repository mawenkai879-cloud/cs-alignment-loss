"""
Basic usage example of CS Alignment Loss
"""
import sys
sys.path.insert(0, '..')

import torch
from cs_alignment import CSAlignmentLoss, CSInfoNCELoss

print("="*60)
print("CS Alignment Loss - Basic Usage Examples")
print("="*60)

# Example 1: Basic CS Loss
print("\n[Example 1] Basic CS Alignment Loss")
print("-" * 60)

loss_fn = CSAlignmentLoss(sigma=1.0)

# Paired data
image_features = torch.randn(32, 512)
text_features = torch.randn(32, 512)

cs_loss = loss_fn(image_features, text_features)
print(f"Paired data (32 images, 32 texts)")
print(f"CS Loss: {cs_loss.item():.6f}")

# Unpaired data
image_features = torch.randn(32, 512)
text_features = torch.randn(48, 512)

cs_loss = loss_fn(image_features, text_features)
print(f"\nUnpaired data (32 images, 48 texts)")
print(f"CS Loss: {cs_loss.item():.6f}")

# Example 2: Combined CS + InfoNCE
print("\n[Example 2] Combined CS + InfoNCE Loss")
print("-" * 60)

combined_fn = CSInfoNCELoss(
    sigma=1.0,
    temperature=0.07,
    cs_weight=1.0,
    infonce_weight=1.0
)

image_features = torch.randn(32, 512)
text_features = torch.randn(32, 512)

total_loss, cs_loss, infonce_loss = combined_fn(image_features, text_features)
print(f"Total Loss: {total_loss.item():.6f}")
print(f"  - CS Loss: {cs_loss.item():.6f}")
print(f"  - InfoNCE Loss: {infonce_loss.item():.6f}")

# Example 3: Training loop integration
print("\n[Example 3] Training Loop Integration")
print("-" * 60)

import torch.optim as optim

# Dummy model
class DummyEncoder(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = torch.nn.Linear(512, 512)
    
    def forward(self, x):
        return torch.nn.functional.normalize(self.fc(x), dim=-1)

image_encoder = DummyEncoder()
text_encoder = DummyEncoder()
optimizer = optim.Adam(
    list(image_encoder.parameters()) + list(text_encoder.parameters()),
    lr=1e-4
)

loss_fn = CSAlignmentLoss(sigma=1.0)

# Simulate one training step
dummy_images = torch.randn(16, 512)
dummy_texts = torch.randn(16, 512)

optimizer.zero_grad()
image_features = image_encoder(dummy_images)
text_features = text_encoder(dummy_texts)
loss = loss_fn(image_features, text_features)
loss.backward()
optimizer.step()

print(f"Training step completed")
print(f"Loss: {loss.item():.6f}")
print(f"Image encoder grad norm: {sum(p.grad.norm() for p in image_encoder.parameters() if p.grad is not None):.6f}")

print("\n" + "="*60)
print("✅ All examples completed!")
print("="*60)
