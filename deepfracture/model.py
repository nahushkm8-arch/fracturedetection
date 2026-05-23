import torch
import torch.nn as nn
from torchvision import models

class BaselineCNN(nn.Module):
    """
    Baseline CNN built from scratch for comparison against transfer learning.
    Uses BatchNorm for stable training and AdaptiveAvgPool to avoid the
    enormous FC layer that the original 128*28*28 flattening would create.
    GradCAM target: model.features[-4]  (last Conv2d layer, index 8)
    """
    def __init__(self, num_classes=2):
        super(BaselineCNN, self).__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1),   # 0
            nn.BatchNorm2d(32),                            # 1
            nn.ReLU(),                                     # 2
            nn.MaxPool2d(kernel_size=2, stride=2),         # 3

            nn.Conv2d(32, 64, kernel_size=3, padding=1),   # 4
            nn.BatchNorm2d(64),                            # 5
            nn.ReLU(),                                     # 6
            nn.MaxPool2d(kernel_size=2, stride=2),         # 7

            nn.Conv2d(64, 128, kernel_size=3, padding=1),  # 8  ← GradCAM target
            nn.BatchNorm2d(128),                           # 9
            nn.ReLU(),                                     # 10
            nn.AdaptiveAvgPool2d(4),                       # 11
        )
        self.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(128 * 4 * 4, 512),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

class DeepFractureModel(nn.Module):
    """
    Transfer learning model using DenseNet169 (used in the original MURA paper).
    """
    def __init__(self, num_classes=2, freeze_layers=True):
        super(DeepFractureModel, self).__init__()

        self.model = models.densenet169(weights=models.DenseNet169_Weights.DEFAULT)

        if freeze_layers:
            for param in self.model.parameters():
                param.requires_grad = False
            # Unfreeze the last dense block and final norm for partial fine-tuning
            for param in self.model.features.denseblock4.parameters():
                param.requires_grad = True
            for param in self.model.features.norm5.parameters():
                param.requires_grad = True

        # Replace classifier head (new params start with requires_grad=True)
        num_ftrs = self.model.classifier.in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.5),
            nn.Linear(num_ftrs, num_classes)
        )

        # Disable inplace ReLU — required for Grad-CAM backward to work correctly
        for module in self.model.modules():
            if isinstance(module, nn.ReLU):
                module.inplace = False

    def freeze_backbone(self):
        """Freeze all layers except the classifier head (use for warmup phase)."""
        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.model.classifier.parameters():
            param.requires_grad = True

    def unfreeze_all(self):
        """Unfreeze every parameter for full fine-tuning (phase 2)."""
        for param in self.model.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.model(x)

class EfficientNetModel(nn.Module):
    """
    Lightweight transfer learning model using EfficientNet-B0.
    ~5M parameters vs DenseNet169's 12M — faster inference, smaller footprint.
    GradCAM target: model.model.features[-1]  (last ConvBNAct block)
    """
    def __init__(self, num_classes=2, freeze_layers=False):
        super(EfficientNetModel, self).__init__()

        self.model = models.efficientnet_b0(weights=models.EfficientNet_B0_Weights.DEFAULT)

        if freeze_layers:
            for param in self.model.parameters():
                param.requires_grad = False

        # Replace classifier head
        in_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(in_features, num_classes)
        )

        # Disable inplace ReLU for Grad-CAM compatibility
        for module in self.model.modules():
            if isinstance(module, nn.ReLU):
                module.inplace = False

    def freeze_backbone(self):
        """Freeze all layers except classifier head (warmup phase)."""
        for param in self.model.parameters():
            param.requires_grad = False
        for param in self.model.classifier.parameters():
            param.requires_grad = True

    def unfreeze_all(self):
        """Unfreeze all parameters for full fine-tuning (phase 2)."""
        for param in self.model.parameters():
            param.requires_grad = True

    def forward(self, x):
        return self.model(x)


if __name__ == "__main__":
    densenet  = DeepFractureModel()
    efficient = EfficientNetModel()
    baseline  = BaselineCNN()
    x = torch.randn(1, 3, 224, 224)
    print("DenseNet169 output shape:   ", densenet(x).shape)
    print("EfficientNet-B0 output shape:", efficient(x).shape)
    print("BaselineCNN output shape:   ", baseline(x).shape)
