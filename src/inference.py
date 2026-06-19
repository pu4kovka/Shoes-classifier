import io
from typing import Dict, Tuple

import torch
import numpy as np
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt
from model import NN, ResNetNN


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
classes = ['Nike Air Forces', 'Nike Air Jordans', 'Nike Air Maxes', 'Nike Cleats', 'Nike Dunks']

inference_transform = transforms.Compose([
    transforms.Resize((244, 244)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])


def predict(image: Image.Image, model: torch.nn.Module) -> Tuple[torch.Tensor, np.ndarray]:
    """Прогоняет изображение через модель и возвращает предсказанный класс с вероятностями.

    :param image: входное изображение (PIL Image)
    :param model: обученная модель классификации
    :return: тапл (индекс предсказанного класса как тензор, вероятности всех классов)
    """
    model.eval()

    x = inference_transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(x)

        probs = torch.softmax(logits, dim=-1)
        preds = torch.argmax(probs, dim=-1)

    return preds, probs[0].cpu().numpy()


def show_result(image: Image.Image, model: torch.nn.Module) -> Tuple[io.BytesIO, Dict[str, float]]:
    """Строит изображение с предсказанием и графиком вероятностей по классам.

    :param image: входное изображение (PIL Image)
    :param model: обученная модель классификации
    :return: тапл (PNG-буфер с графиком, словарь {класс: вероятность})
    """
    preds, probs = predict(image, model)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    ax1.imshow(image)
    ax1.axis('off')
    ax1.set_title(f'Предсказание: {classes[preds]}', fontsize=14)

    colors = ['green' if i == preds else 'steelblue' for i in range(len(classes))]
    ax2.barh(classes, probs, color=colors)
    ax2.set_xlabel('Вероятность')
    ax2.set_title('Уверенность модели')
    ax2.set_xlim(0, 1)

    for i, prob in enumerate(probs):
        ax2.text(prob + 0.01, i, f'{prob:.2%}', va='center')

    plt.tight_layout()

    buf = io.BytesIO()
    plt.savefig(buf, format="png")
    buf.seek(0)
    plt.close()

    probabilities = {
        classes[i]: round(float(probs[i]), 4)
        for i in range(len(classes))
    }

    return buf, probabilities

# if __name__ == "__main__":
#     model = ResNetNN(5).to(device)
#     model.load_state_dict(torch.load("best_model_resnet.pt"))

#     show_result(model)