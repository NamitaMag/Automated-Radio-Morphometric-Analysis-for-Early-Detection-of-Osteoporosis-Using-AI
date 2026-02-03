import torch
import torch.nn as nn
import torch.nn.functional as F
from transformers import AutoModel, AutoConfig
from torchvision import models
from torchmetrics.classification import BinaryAccuracy, BinaryF1Score, BinaryAUROC
import time
from tqdm.auto import tqdm
import os

# --- 1. Configuration ---
NUM_CLASSES = 2
DEIT_MODEL_NAME = 'facebook/deit-small-patch16-224'
INPUT_IMAGE_SIZE = 128
DEIT_FEATURE_DIM = 384 # Size of DeiT-Small CLS token
RESNET_FEATURE_DIM = 2048 # Size of ResNet-50's final layer features
DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
SEED = 42

# --- 2. Dual-Branch DeiT Model (Hybrid Architecture) ---

class DualBranchDeiT(nn.Module):
    def __init__(self, model_name, num_labels, input_size, feature_dim):
        super().__init__()
        
        config = AutoConfig.from_pretrained(model_name)
        config.image_size = input_size 
        patch_size = config.patch_size 
        num_patches = (input_size // patch_size) ** 2
        config.num_position_embeddings = num_patches + 1 

        base_deit = AutoModel.from_pretrained(
            model_name, 
            config=config, 
            ignore_mismatched_sizes=True,
        )
        self.deit_feature_extractor = base_deit 
        
        # Freeze the backbone
        for param in self.deit_feature_extractor.parameters():
            param.requires_grad = False
        
        # Classification Head (trained part)
        self.classifier = nn.Sequential(
            nn.Linear(2 * feature_dim, 512), 
            nn.BatchNorm1d(512),
            nn.ReLU(),
            nn.Dropout(0.6), 
            nn.Linear(512, num_labels)
        )

    def forward(self, left_crop, right_crop):
        f_L = self.deit_feature_extractor(left_crop).last_hidden_state[:, 0, :] 
        f_R = self.deit_feature_extractor(right_crop).last_hidden_state[:, 0, :] 
        fused_features = torch.cat((f_L, f_R), dim=1)
        return self.classifier(fused_features)

# --- 3. Dual-Branch ResNet50 Model (Local Features) ---

class DualBranchResNet(nn.Module):
    def __init__(self, num_labels, feature_dim):
        super().__init__()
        
        # Load pre-trained ResNet-50 and remove the final classification layer
        resnet = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V1)
        # Use modules up to the global average pooling layer
        self.resnet_feature_extractor = nn.Sequential(*(list(resnet.children())[:-1]))
        
        # Freeze the backbone
        for param in self.resnet_feature_extractor.parameters():
            param.requires_grad = False
            
        # Classification Head (trained part)
        self.classifier = nn.Sequential(
            # Input is 2 * 2048 (Left + Right features)
            nn.Linear(2 * feature_dim, 1024), 
            nn.BatchNorm1d(1024),
            nn.ReLU(),
            nn.Dropout(0.6),
            nn.Linear(1024, num_labels)
        )

    def forward(self, left_crop, right_crop):
        # Flatten the features after GAP (Global Average Pooling)
        # Output shape: [batch_size, 2048, 1, 1] -> [batch_size, 2048]
        f_L = self.resnet_feature_extractor(left_crop).flatten(start_dim=1)
        f_R = self.resnet_feature_extractor(right_crop).flatten(start_dim=1)
        
        fused_features = torch.cat((f_L, f_R), dim=1)
        return self.classifier(fused_features)