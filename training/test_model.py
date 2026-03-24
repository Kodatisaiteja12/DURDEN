import sys
import os

# Add project root to Python path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from model.transformer import DavinciLLM

model = DavinciLLM()
x = torch.randint(0, 200, (2, 16))

out = model(x)
print("Output shape:", out.shape)
