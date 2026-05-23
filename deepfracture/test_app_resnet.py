import app
import torch
import torch.nn.functional as F
from PIL import Image
from utils import get_transforms
from gradcam import GradCAM

# Must match a valid choice from app.py's sidebar radio
model_choice = "DenseNet169 (Transfer Learning)"
model, risk_model, device = app.load_models(model_choice)

# DenseNet169 target layer for Grad-CAM (final batch-norm before global pool)
target_layer = model.model.features.norm5

img = Image.open('test_img.jpg')
transform = get_transforms(is_train=False)
input_tensor = transform(img).unsqueeze(0).to(device)

grad_cam = GradCAM(model, target_layer)
output = model(input_tensor)
probs = F.softmax(output, dim=1)
conf_score, pred_class = torch.max(probs, 1)

heatmap, _ = grad_cam.generate_heatmap(input_tensor, target_class=pred_class.item())
print("DenseNet169 GradCAM SUCCESS!")
