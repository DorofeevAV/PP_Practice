"""Читает разметку CVAT COCO Detection и готовит батчи PyTorch."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


def _read_annotations(dataset_dir):
    """Загружает общую разметку изображений, объектов и классов."""
    path = Path(dataset_dir) / "annotations_cvat.json"
    with path.open(encoding="utf-8") as file:
        return json.load(file)


def _read_categories(coco):
    """Проверяет категории и упорядочивает их по идентификаторам COCO."""
    items = coco["categories"]
    categories = {}
    for item in items:
        category_id = item["id"]
        name = item["name"]
        if (
            not isinstance(category_id, int)
            or not isinstance(name, str)
            or not name.strip()
            or category_id in categories
        ):
            raise ValueError("Некорректный идентификатор или имя класса CVAT.")
        categories[category_id] = name
    if not categories or len(set(categories.values())) != len(categories):
        raise ValueError("В разметке CVAT нужны уникальные непустые классы.")
    return dict(sorted(categories.items()))


def load_class_names(dataset_dir):
    """Возвращает имена классов в порядке возрастания их ID в CVAT."""
    return tuple(_read_categories(_read_annotations(dataset_dir)).values())


class CvatDataset(Dataset):
    """Читает JPEG и рамки одной выборки из общей разметки CVAT.

    Координаты COCO (x, y, ширина, высота) переводятся в xyxy.
    Изображение и рамки приводятся к размеру input_size (высота,
    ширина). У фоновых кадров список рамок пуст.
    """

    def __init__(self, root, split, *, class_names, input_size):
        self.root = Path(root).resolve()
        self.input_size = input_size
        coco = _read_annotations(self.root)
        categories = _read_categories(coco)
        names = tuple(class_names)
        if sorted(categories.values()) != sorted(names):
            raise ValueError("Классы CVAT отличаются от классов модели.")
        class_ids = {
            key: names.index(name) for key, name in categories.items()
        }

        # Рамки и номера классов собираются один раз при чтении JSON.
        targets = {}
        for ann in coco["annotations"]:
            if ann.get("iscrowd", 0):
                continue
            x, y, width, height = ann["bbox"]
            label = class_ids[ann["category_id"]]
            targets.setdefault(ann["image_id"], []).append(
                (x, y, x + width, y + height, label)
            )

        self.samples = []
        for item in coco["images"]:
            relative = Path(item["file_name"])
            if relative.parts[:2] != ("images", split):
                continue
            path = (self.root / relative).resolve()
            if not path.is_relative_to(self.root / "images" / split):
                raise ValueError(f"Недопустимый путь в разметке — {relative}")
            size = item["height"], item["width"]
            objects = targets.get(item["id"], [])
            self.samples.append((path, size, objects))
        if not self.samples:
            raise ValueError(f"В разметке нет выборки {split}.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, size, objects = self.samples[index]
        # NumPy позволяет читать пути с кириллицей в Windows.
        encoded = np.fromfile(path, dtype=np.uint8)
        image = cv2.imdecode(encoded, cv2.IMREAD_COLOR)
        if image is None or image.shape[:2] != size:
            raise ValueError(f"Размер изображения отличается от CVAT — {path}")
        height, width = size
        out_h, out_w = self.input_size
        if width * 9 == height * 16:
            # Воспроизводим срез по 4 строки с краёв кадра на плате.
            scaled_w, scaled_h = out_w, out_h + 8
            dx, dy = 0, -4
            image = cv2.resize(image, (scaled_w, scaled_h))[4:-4]
        else:
            # Вертикальный кадр сохраняет пропорции за счёт полей.
            scale = min(out_w / width, out_h / height)
            scaled_w = max(1, round(width * scale))
            scaled_h = max(1, round(height * scale))
            dx, dy = (out_w - scaled_w) // 2, (out_h - scaled_h) // 2
            resized = cv2.resize(image, (scaled_w, scaled_h))
            image = np.full((out_h, out_w, 3), 114, dtype=np.uint8)
            image[dy:dy + scaled_h, dx:dx + scaled_w] = resized

        # Обрезанная за пределами кадра часть рамки не участвует в loss.
        rows = torch.tensor(objects, dtype=torch.float32).reshape(-1, 5)
        x1, y1, x2, y2, labels = rows.unbind(dim=1)
        x1 = (x1 * (scaled_w / width) + dx).clamp(0, out_w)
        x2 = (x2 * (scaled_w / width) + dx).clamp(0, out_w)
        y1 = (y1 * (scaled_h / height) + dy).clamp(0, out_h)
        y2 = (y2 * (scaled_h / height) + dy).clamp(0, out_h)
        keep = (x2 > x1) & (y2 > y1)
        boxes = torch.stack((x1, y1, x2, y2), dim=1)[keep]
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(rgb).permute(2, 0, 1)
        return image, boxes, labels[keep].long()


def _collate(samples):
    """Собирает кадры и дополняет списки объектов меткой −1."""
    images, frames, classes = zip(*samples)
    count = max(1, max(map(len, frames)))
    boxes = torch.zeros((len(images), count, 4), dtype=torch.float32)
    labels = torch.full((len(images), count), -1, dtype=torch.long)
    for index, (frame_boxes, frame_labels) in enumerate(zip(frames, classes)):
        boxes[index, :len(frame_boxes)] = frame_boxes
        labels[index, :len(frame_labels)] = frame_labels
    return torch.stack(images), boxes, labels


def make_loader(
    dataset_dir, split, batch_size, device, *, class_names, input_size,
    workers=0,
):
    """Создаёт батчи RGB в uint8 и перемешивает только train."""
    return DataLoader(
        CvatDataset(
            dataset_dir, split, class_names=class_names, input_size=input_size,
        ),
        batch_size=batch_size,
        shuffle=split == "train",
        collate_fn=_collate,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=device.type == "cuda",
    )
