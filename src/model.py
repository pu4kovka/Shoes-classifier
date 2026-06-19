from torch import nn
from torchvision import models

class SelfAttention(nn.Module): 
    def __init__(self, embed_dim, num_heads):
        super().__init__()
        self.attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
    
    def forward(self, x):
        x, _ = self.attn(query=x, key=x, value=x)
        return x

class NN(nn.Module):
    def __init__(self, ):
        super().__init__()

        self.conv1 = nn.Conv2d(3, 32, kernel_size=(1,1), padding="same")
        self.conv2 = nn.Conv2d(32, 128, kernel_size=(3,3), padding="same")

        self.relu = nn.ReLU()
        self.maxpool = nn.MaxPool2d(kernel_size=(5,5))

        self.complex_blocks = nn.Sequential(
            nn.Conv2d(128, 128, kernel_size=(4, 4)),
            nn.GELU(),
            nn.Dropout(p=0.3),
            nn.Conv2d(128, 128, kernel_size=(1,1), groups=128),
            nn.Conv2d(128, 256, kernel_size=(2, 2), stride=(3,3)),
        )

        self.norm = nn.LayerNorm(256)    

        self.transformers_blocks = nn.Sequential(
            SelfAttention(embed_dim=256, num_heads=8),
            nn.Linear(256, 512),
            nn.ReLU(),
            nn.Linear(512, 128)
        )

        self.finalLayer = nn.Linear(128, 5)

    def forward(self, x):
        x = self.relu(self.conv1(x))
        x = self.relu(self.conv2(x))
        x = self.maxpool(x)

        x = self.complex_blocks(x)

        x = x.permute(0, 2, 3, 1)
        B, H, W, C = x.shape
        x = x.view(B, H*W, C)

        x = self.norm(x)               
        x = self.transformers_blocks(x)

        x = x.mean(dim=1)               
        x = self.finalLayer(x)
        return x    
    


class ResNetNN(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        self.model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)

        for param in self.model.parameters():
            param.requires_grad = False

        for param in self.model.layer4.parameters():
            param.requires_grad = True

        in_features = self.model.fc.in_features
        self.model.fc = nn.Linear(in_features, num_classes)

    def forward(self, x):
        return self.model(x)