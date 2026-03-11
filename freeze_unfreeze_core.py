import torch
import torch.nn as nn
from torchvision import models

model = models.densenet121(weights=models.DenseNet121_Weights.IMAGENET1K_V1)
model.classifier = nn.Linear(model.classifier.in_features, 1)  # binary output

# Phase 1: freeze backbone
for name, param in model.named_parameters():
    if "classifier" not in name:
        param.requires_grad = False

# optimizer 只會更新 requires_grad=True 的參數（也就是 classifier）
optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=1e-3)

# Phase 2: unfreeze all
for param in model.parameters():
    param.requires_grad = True

optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)