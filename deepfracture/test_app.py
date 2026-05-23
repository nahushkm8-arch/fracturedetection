import torch
from PIL import Image
import app
import cv2

# test risk features extraction
try:
    from utils import get_transforms, extract_image_features
    mean_int, std_dev, edge_density, contrast, homogeneity = extract_image_features('test_img.jpg')
    print("Features extracted:", mean_int, std_dev, edge_density, contrast, homogeneity)

    from risk_model import RiskStratificationModel
    risk_model = RiskStratificationModel()
    risk = risk_model.predict_risk(0.95, mean_int, std_dev, edge_density, contrast, homogeneity, 50, 1, 25.0)
    print("Risk predicted:", risk)

    # Test baseline CNN gradcam
    print("Testing BaselineCNN")
    model_choice = "Baseline CNN (Scratch)"
    model, _, device = app.load_models(model_choice)
    target_layer = model.features[-4]  # Conv2d(64,128), index 8
    print(target_layer)

    img = Image.open('test_img.jpg')
    transform = get_transforms(is_train=False)
    input_tensor = transform(img).unsqueeze(0).to(device)

    from gradcam import GradCAM, overlay_heatmap
    grad_cam = GradCAM(model, target_layer)
    import torch.nn.functional as F
    output = model(input_tensor)
    probs = F.softmax(output, dim=1)
    conf_score, pred_class = torch.max(probs, 1)

    heatmap, _ = grad_cam.generate_heatmap(input_tensor, target_class=pred_class.item())
    print("Baseline GradCAMSUCCESS!")

except Exception as e:
    import traceback
    traceback.print_exc()
