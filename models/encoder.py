import torch
import torch.nn as nn
import torchvision.models as models


class EncoderCNN(nn.Module):
    """
    CNN Encoder using a pretrained ResNet-50.
    """

    def __init__(self, embed_size):
        super().__init__()

        # Load pretrained ResNet-50
        resnet = models.resnet50(
            weights=models.ResNet50_Weights.DEFAULT
        )

        # Remove the final classification layer
        modules = list(resnet.children())[:-1]

        # Feature extractor
        self.resnet = nn.Sequential(*modules)

        # Freeze all ResNet parameters
        for parameter in self.resnet.parameters():
            parameter.requires_grad = False

        # Project ResNet features to the embedding size
        self.linear = nn.Linear(
            resnet.fc.in_features,
            embed_size
        )

        # Normalize the output features
        self.batch_norm = nn.BatchNorm1d(embed_size)

    def forward(self, images):
        """
        Extract image features.
        """

        # Extract features using ResNet
        features = self.resnet(images)

        # Flatten the output
        features = features.reshape(features.size(0), -1)

        # Project to embedding size
        features = self.linear(features)

        # Normalize features
        features = self.batch_norm(features)

        return features