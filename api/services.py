import torch
import sys
import os
sys.path.append("../src")
from model import ResNetNN, NN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

def load_model(weights_path: str, num_classes: int = 5):
    model = ResNetNN(num_classes).to(device)
    model.load_state_dict(torch.load(weights_path, map_location=device))
    model.eval()
    print(f"Модель загружена из {weights_path}")
    return model