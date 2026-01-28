import torch
import torch.nn as nn
import torchvision.models as models
import torch.nn.functional as F


class PatchCore(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.backbone_name = cfg.model.patchcore.backbone
        self.layers_to_extract = cfg.model.patchcore.layers  # e.g. ['layer2', 'layer3']
        self.device = torch.device(cfg.training.device)

        # 1. Load Pretrained Backbone (ResNet50)
        # Weights='DEFAULT' gives the best ImageNet weights
        self.backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)

        # 2. Freeze Backbone (We do not train it)
        self.backbone.to(self.device)
        self.backbone.eval()
        for param in self.backbone.parameters():
            param.requires_grad = False

        # 3. Register Hooks to capture intermediate outputs
        self.features = {}
        for layer in self.layers_to_extract:
            # ResNet layer names: layer1, layer2, layer3, layer4
            hook_layer = getattr(self.backbone, layer)
            hook_layer.register_forward_hook(self._hook(layer))

    def _hook(self, name):
        def hook(module, input, output):
            self.features[name] = output

        return hook

    def forward(self, x):
        """
        Forward pass extracts features, does NOT compute classification.
        Returns: Dict of feature maps {layer2: [B, C, H, W], ...}
        """
        # Clear previous hooks
        self.features = {}

        # Pass through backbone
        _ = self.backbone(x)

        return self.features

    def embed(self, features):
        """
        Converts feature maps into embeddings for the Memory Bank.
        1. Average Pool (Local smoothing)
        2. Resize to match largest feature map
        3. Concatenate channel-wise
        """
        embeddings = []
        for layer_name in self.layers_to_extract:
            f = features[layer_name]  # [B, C, H, W]

            # Local Smoothing (Paper recommendation)
            f = F.avg_pool2d(f, 3, stride=1, padding=1)
            embeddings.append(f)

        # Resize all to match the first layer's spatial resolution
        # Usually layer2 is larger (28x28) than layer3 (14x14)
        target_h, target_w = embeddings[0].shape[2], embeddings[0].shape[3]

        resized_embeddings = []
        for emb in embeddings:
            if emb.shape[2] != target_h:
                emb = F.interpolate(emb, size=(target_h, target_w), mode='bilinear', align_corners=False)
            resized_embeddings.append(emb)

        # Concatenate along Channel dimension
        # [B, C1, H, W] + [B, C2, H, W] -> [B, C1+C2, H, W]
        embedding = torch.cat(resized_embeddings, dim=1)

        return embedding