import torch
from model import UNet

ckpt_path = "ckpt_no_graph_bs8_s42.pth"  # change if needed

model = UNet()
state = torch.load(ckpt_path, map_location="cpu")
model.load_state_dict(state)

total_params = sum(p.numel() for p in model.parameters())
print("Total parameters:", total_params)