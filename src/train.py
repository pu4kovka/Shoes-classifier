from typing import List, Tuple

import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.metrics import accuracy_score, f1_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
from model import NN, ResNetNN
from dataset_ import get_dataloaders

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

best_val_accuracy = 0
epochs = 100
train_losses = []
train_accuracies = []
val_losses = []
val_accuracies = []


def confusion_matrix_graphic(Y_true: List[int], Y_pred: List[int]) -> None:
    """Строит и отображает тепловую карту матрицы ошибок.

    :param Y_true: реальные метки классов
    :param Y_pred: предсказанные моделью метки классов
    """
    cm = confusion_matrix(Y_true, Y_pred)
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
    plt.xlabel("Предсказано моделью")
    plt.ylabel("Реально было")
    plt.show()


def losses_accurasies_graphic() -> None:
    """Строит графики истории loss и accuracy на train и val за всё обучение."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    ax1.plot(train_losses, label="Train Loss", color="blue", linewidth=2)
    ax1.plot(val_losses, label="Val Loss", color="orange", linewidth=2)
    ax1.set_title("История изменения Loss", fontsize=14)
    ax1.set_xlabel('Эпохи', fontsize=12)
    ax1.set_ylabel('Значение Loss', fontsize=12)
    ax1.grid(True)
    ax1.legend()

    ax2.plot(train_accuracies, label="Train accuracies", color="blue", linewidth=2)
    ax2.plot(val_accuracies, label="Val accuracies", color="orange", linewidth=2)
    ax2.set_title("История изменения Accuracy", fontsize=14)
    ax2.set_xlabel('Эпохи', fontsize=12)
    ax2.set_ylabel('Значение Accuracy', fontsize=12)
    ax2.grid(True)
    ax2.legend()

    plt.tight_layout()
    plt.show()


def train_epoch(
    dataloader: DataLoader,
    model: nn.Module,
    loss_fn: nn.Module,
    optimizer: torch.optim.Optimizer,
    epoch: int,
) -> Tuple[float, float]:
    """Прогоняет одну эпоху обучения по всему train-датасету.

    :param dataloader: загрузчик тренировочных данных
    :param model: обучаемая модель
    :param loss_fn: функция потерь
    :param optimizer: оптимизатор
    :param epoch: номер текущей эпохи (для логирования)
    :return: тапл (средний loss за эпоху, accuracy за эпоху)
    """
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []

    for image, label in dataloader:
        image = image.to(device)
        label = label.to(device)

        logits = model(image)

        loss = loss_fn(logits, label)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        preds = torch.argmax(logits, dim=-1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(label.cpu().numpy())
        total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)

    print(f"TRAIN {epoch} | loss {avg_loss:.4f} | acc {accuracy:.4f}")

    return avg_loss, accuracy


def val_epoch(
    dataloader: DataLoader,
    model: nn.Module,
    loss_fn: nn.Module,
    epoch: int,
) -> Tuple[float, float]:
    """Прогоняет одну эпоху валидации и сохраняет модель при улучшении accuracy.

    :param dataloader: загрузчик валидационных данных
    :param model: оцениваемая модель
    :param loss_fn: функция потерь
    :param epoch: номер текущей эпохи (для логирования)
    :return: тапл (средний loss за эпоху, accuracy за эпоху)
    """
    global best_val_accuracy
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for image, label in dataloader:
            image = image.to(device)
            label = label.to(device)

            logits = model(image)
            loss = loss_fn(logits, label)

            preds = torch.argmax(logits, dim=-1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(label.cpu().numpy())
            total_loss += loss.item()

    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average="weighted")
    print(f"VAL {epoch} | loss {avg_loss:.4f} | acc {accuracy:.4f}")
    print(f"F1: {f1:.4f}")

    if accuracy > best_val_accuracy:
        best_val_accuracy = accuracy
        torch.save(model.state_dict(), "best_model_resnet.pt")

    if epoch % 10 == 0:
        confusion_matrix_graphic(all_labels, all_preds)

    return avg_loss, accuracy


def main() -> None:
    """Запускает полный цикл обучения модели на epochs эпох и строит итоговые графики."""
    model = ResNetNN(5).to(device)
    loss_fn = nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    train_data, val_data = get_dataloaders()

    for epoch in range(epochs):
        train_loss, train_accuracy = train_epoch(train_data, model, loss_fn, optimizer, epoch)
        train_losses.append(train_loss)
        train_accuracies.append(train_accuracy)

        val_loss, val_accuracy = val_epoch(val_data, model, loss_fn, epoch)
        val_losses.append(val_loss)
        val_accuracies.append(val_accuracy)

        scheduler.step()

    losses_accurasies_graphic()


if __name__ == "__main__":
    main()