"""
Smoke-test: verify GradCAM works end-to-end on a minimal Conv model.
GradCAM requires a spatial feature map (4-D tensor); nn.Linear output is
2-D and cannot be averaged over spatial dims — use a Conv layer as target.
"""
import torch
import torch.nn as nn
from gradcam import GradCAM


class DummyConvModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3, 8, kernel_size=3, padding=1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc   = nn.Linear(8, 2)

    def forward(self, x):
        x = self.conv(x)   # (B, 8, H, W)  ← GradCAM target
        x = self.pool(x).flatten(1)
        return self.fc(x)


model       = DummyConvModel()
target_layer = model.conv   # spatial conv output → valid GradCAM target

grad_cam = GradCAM(model, target_layer)
input_tensor = torch.randn(1, 3, 32, 32)

heatmap, target_cls = grad_cam.generate_heatmap(input_tensor, target_class=0)
assert heatmap is not None, "heatmap should not be None"
assert heatmap.ndim == 2,   "heatmap must be 2-D (H, W)"
print(f"GradCAM smoke-test PASSED  (target_class={target_cls}, "
      f"heatmap shape={heatmap.shape})")
