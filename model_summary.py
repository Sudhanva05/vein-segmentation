import torch
from torchinfo import summary
from model import UNet
from discriminator import PatchDiscriminator

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Generator
model = UNet().to(device)

print("\n===== GENERATOR SUMMARY =====\n")
summary(model, input_size=(1, 3, 512, 512))

# Parameter count manually
total_params = sum(p.numel() for p in model.parameters())
trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

print(f"\nGenerator Total Parameters: {total_params:,}")
print(f"Generator Trainable Parameters: {trainable_params:,}")

# Discriminator
D = PatchDiscriminator().to(device)

print("\n===== DISCRIMINATOR SUMMARY =====\n")
summary(D, input_size=[(1, 3, 512, 512), (1, 1, 512, 512)])

d_total = sum(p.numel() for p in D.parameters())
d_trainable = sum(p.numel() for p in D.parameters() if p.requires_grad)

print(f"\nDiscriminator Total Parameters: {d_total:,}")
print(f"Discriminator Trainable Parameters: {d_trainable:,}")