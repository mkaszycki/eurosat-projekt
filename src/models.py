# definicje modeli
# wlasna cnn: rola 2, transfer learning: rola 3

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class EuroSatCNN(nn.Module):
    def __init__(self, num_classes=10, dropout=0.5):
        super().__init__()
        # czesc konwolucyjna: wyciaga cechy ze zdjecia
        self.conv1 = nn.Conv2d(3, 32, kernel_size=3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)

        # czesc liniowa: na podstawie cech decyduje o klasie
        self.fc1 = nn.Linear(128 * 8 * 8, 256)
        self.dropout = nn.Dropout(dropout)
        self.fc2 = nn.Linear(256, num_classes)

    def forward(self, x):
        x = self.pool(F.relu(self.conv1(x)))  # [batch, 32, 32, 32]
        x = self.pool(F.relu(self.conv2(x)))  # [batch, 64, 16, 16]
        x = self.pool(F.relu(self.conv3(x)))  # [batch, 128, 8, 8]
        x = torch.flatten(x, 1)               # [batch, 8192]
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)                    # [batch, 10]


def build_transfer_model(num_classes=10, pretrained=True, tylko_fc=False):
    """mobilenetv2 (google) wytrenowany na imagenet z nowa ostatnia warstwa na num_classes klas

    pretrained=True  -> pobiera wagi z imagenet (do treningu)
    pretrained=False -> losowe wagi (wystarczy przy wczytywaniu naszego .pt)
    tylko_fc=True    -> zamraza cala siec poza ostatnia warstwa
    """
    wagi = models.MobileNet_V2_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.mobilenet_v2(weights=wagi)

    # zamrazamy wagi wytrenowane na imagenet (nie beda aktualizowane)
    if tylko_fc:
        for parametr in model.parameters():
            parametr.requires_grad = False

    # klasyfikator mobilenetv2 to: dropout -> linear(1280 -> 1000 klas imagenet)
    # podmieniamy linear na 1280 -> 10 klas eurosat
    # nowa warstwa ma requires_grad=True, wiec zawsze sie uczy
    model.classifier[1] = nn.Linear(model.classifier[1].in_features, num_classes)
    return model
