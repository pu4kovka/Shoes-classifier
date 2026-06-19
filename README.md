# Nike Shoe Classifier

Классификатор кроссовок Nike по фото — определяет одну из 5 моделей:
Air Forces, Air Jordans, Air Maxes, Cleats, Dunks.

## Установка

```bash
git clone https://github.com/pu4kovka/shoes_classifier.git
cd shoes_classifirer

python -m venv venv
venv\Scripts\activate 

pip install -r requirements.txt
```

## Датасет

Положи датасет в папку `dataset/` со структурой:
```
dataset/
  train/
    nike_air_forces/
    nike_air_jordans/
    ...
  val/
    nike_air_forces/
    ...
```

## Обучение

```bash
python train.py
```
Лучшая модель по val accuracy сохраняется в `best_model_resnet.pt`
(веса тоже не входят в git — см. ниже, как получить готовую модель).

## Запуск API

```bash
cd api
uvicorn main:app --reload
```

Проверка:
```bash
curl http://localhost:8000/health
```

Предсказание по фото:
```bash
curl -X POST http://localhost:8000/predict/image \
  -F "file=@путь/к/фото.jpg" \
  --output result.png
```
Вернёт PNG с картинкой и графиком вероятностей по классам.

## Готовые веса модели

Файл `best_model_resnet.pt` не лежит в репозитории (слишком большой для
git). Либо обучи модель сам командой выше, либо скачай готовые веса из
Releases этого репозитория и положи файл в корень проекта.

## Структура проекта

```
dataset_.py    загрузка и аугментация данных
model.py       архитектуры моделей (NN, ResNetNN)
train.py       обучение и валидация
inference.py   предсказание + визуализация результата
api/
  main.py      FastAPI-приложение
  schemas.py   Pydantic-схемы ответов
  services.py  загрузка модели при старте
```