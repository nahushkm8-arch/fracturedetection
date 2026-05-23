import torch
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt


class GradCAM:
    def __init__(self, model, target_layer):
        """
        Grad-CAM using retain_grad() + backward().
        Compatible with DenseNet's functional inplace ReLU ops.
        """
        self.model = model
        self.target_layer = target_layer

    def generate_heatmap(self, input_image, target_class=None):
        """
        Generate Grad-CAM heatmap.
        Strategy:
          1. Detach and re-enable grad on input → builds full computation graph.
          2. retain_grad() on feature map inside forward hook → allows .grad on non-leaf.
          3. score.backward() → fills feature.grad cleanly.
          4. No backward hooks → avoids the inplace ReLU conflict entirely.
        """
        self.model.eval()

        features_holder = {}

        def forward_hook(module, input, output):
            # output is a non-leaf tensor; retain_grad() lets us read .grad later
            features_holder['features'] = output
            output.retain_grad()

        hook = self.target_layer.register_forward_hook(forward_hook)

        try:
            with torch.enable_grad():
                # Fresh tensor with grad enabled — builds complete computation graph
                x = input_image.detach().requires_grad_(True)

                output = self.model(x)

                if target_class is None:
                    target_class = int(output.argmax(dim=1).item())

                # Zero any existing grads
                self.model.zero_grad()
                if x.grad is not None:
                    x.grad.zero_()

                # Backward from class score
                score = output[0, target_class]
                score.backward()

            features = features_holder.get('features')
            if features is None:
                raise ValueError("Forward hook did not capture feature maps.")

            grads = features.grad
            if grads is None:
                raise ValueError(
                    "feature.grad is None — the feature map is not in the "
                    "computation graph. Check target_layer."
                )

            # Global Average Pool of gradients → importance weights per channel
            weights = grads.mean(dim=(2, 3), keepdim=True)

            # Weighted sum of feature maps
            cam = (weights * features.detach()).sum(dim=1).squeeze(0)

            # ReLU: keep only positive contributions
            cam = F.relu(cam)
            cam = cam.cpu().numpy()

            # Normalise to [0, 1]
            cam_min, cam_max = cam.min(), cam.max()
            cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)

            return cam, target_class

        finally:
            hook.remove()


def overlay_heatmap(original_img_path, heatmap, save_path=None):
    """
    Overlay the Grad-CAM heatmap on the original image.
    """
    raw_img = cv2.imread(original_img_path)
    if raw_img is None:
        raise ValueError(f"Could not read image at {original_img_path}")
    raw_img = cv2.cvtColor(raw_img, cv2.COLOR_BGR2RGB)

    heatmap_resized = cv2.resize(heatmap, (raw_img.shape[1], raw_img.shape[0]))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    colormap = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
    colormap = cv2.cvtColor(colormap, cv2.COLOR_BGR2RGB)

    alpha = 0.5
    overlayed = cv2.addWeighted(raw_img, alpha, colormap, 1 - alpha, 0)

    if save_path:
        plt.imsave(save_path, overlayed)

    return overlayed
