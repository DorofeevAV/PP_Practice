"""Загрузка рамок из CVAT COCO JSON для обучения и проверки YOLO."""

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
from ultralytics.data.dataset import YOLODataset
from ultralytics.data.utils import get_split_fraction
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator
from ultralytics.nn.autobackend import check_class_names
from ultralytics.utils import YAML, colorstr
from ultralytics.utils.torch_utils import unwrap_model


class _CvatDataset(YOLODataset):
    def get_img_files(self, img_path):
        # Список изображений и их размеры берём из JSON.
        return []

    def get_labels(self):
        root = Path(self.data["path"]).resolve()
        split_dir = Path(self.img_path).resolve()
        json_path = root / "annotations_cvat.json"
        try:
            with json_path.open(encoding="utf-8") as file:
                coco = json.load(file)
            images, annotations, categories = (
                coco["images"], coco["annotations"], coco["categories"]
            )
        except (KeyError, TypeError, ValueError) as error:
            raise ValueError(f"Invalid COCO Detection file: {json_path}") from error

        names = self.data["names"]
        if self.single_cls and names == {0: "item"}:
            # В режиме одного класса тренер подменяет имена. Для фильтрации нужны исходные.
            names = check_class_names(YAML.load(self.data["yaml_file"])["names"])
        class_by_name = {name: index for index, name in names.items()}
        try:
            class_by_category = {item["id"]: class_by_name[item["name"]] for item in categories}
        except (KeyError, TypeError) as error:
            raise ValueError(f"COCO categories do not match dataset.yaml: {json_path}") from error
        if len(class_by_category) != len(categories) or set(class_by_category.values()) != set(names):
            raise ValueError(f"COCO categories do not match dataset.yaml: {json_path}")

        records = {}
        paths = set()
        for image in images:
            try:
                image_id = image["id"]
                relative = Path(image["file_name"])
                width, height = image["width"], image["height"]
            except (KeyError, TypeError) as error:
                raise ValueError(f"Invalid COCO image in {json_path}: {image!r}") from error
            if relative.anchor or ".." in relative.parts or not relative.name:
                raise ValueError(f"COCO file_name must be relative to {root}: {relative}")
            path = (root / relative).resolve()
            if (
                not path.is_relative_to(root) or image_id in records or path in paths
                or type(width) is not int or type(height) is not int or min(width, height) < 1
            ):
                raise ValueError(f"Invalid or duplicate COCO image in {json_path}: {image!r}")
            records[image_id] = path, width, height
            paths.add(path)

        boxes = defaultdict(list)
        for annotation in annotations:
            try:
                image_id = annotation["image_id"]
                cls = class_by_category[annotation["category_id"]]
                _, width, height = records[image_id]
                x, y, w, h = map(float, annotation["bbox"])
            except (KeyError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid COCO annotation in {json_path}: {annotation!r}") from error
            if (
                annotation.get("iscrowd", 0) or not all(map(math.isfinite, (x, y, w, h)))
                or min(x, y) < 0 or min(w, h) <= 0 or x + w > width + 1e-6 or y + h > height + 1e-6
            ):
                raise ValueError(f"Invalid detection box in {json_path}: {annotation!r}")
            # Переводим левый верхний угол в центр, затем делим на размеры кадра.
            boxes[image_id].append([cls, (x + w / 2) / width, (y + h / 2) / height, w / width, h / height])

        selected = sorted(
            (path, image_id, width, height)
            for image_id, (path, width, height) in records.items()
            if path.is_relative_to(split_dir)
        )
        if not selected:
            raise FileNotFoundError(f"No images from {json_path} belong to {split_dir}")
        for path, _, _, _ in selected:
            if not path.is_file():
                raise FileNotFoundError(f"Image listed in {json_path} does not exist: {path}")
        count = self.fraction if isinstance(self.fraction, int) else max(1, round(len(selected) * self.fraction))
        labels = []
        for path, image_id, width, height in selected[:count]:
            rows = np.asarray(boxes[image_id], dtype=np.float32).reshape(-1, 5)
            labels.append({
                "im_file": str(path),
                "shape": (height, width),
                "cls": rows[:, :1],
                "bboxes": rows[:, 1:],
                "segments": [],
                "keypoints": None,
                "normalized": True,
                "bbox_format": "xywh",
            })
        self.im_files = [label["im_file"] for label in labels]
        return labels


def _build_dataset(args, img_path, mode, batch, data, stride, rect=False):
    training = mode == "train"
    split = "train" if training else args.split or "val"
    fraction = 1.0 if data.get("complete") else get_split_fraction(args.fraction, split)
    return _CvatDataset(
        img_path=img_path,
        imgsz=args.imgsz,
        batch_size=batch,
        augment=training,
        hyp=args,
        rect=args.rect or rect,
        cache=args.cache or None,
        single_cls=args.single_cls or False,
        stride=stride,
        pad=0.0 if training else 0.5,
        prefix=colorstr(f"{mode}: "),
        task=args.task,
        classes=args.classes,
        data=data,
        fraction=fraction,
        tile=args.tile,
    )


class CvatDetectionTrainer(DetectionTrainer):
    """Тренер YOLO Detection, который читает разметку из CVAT JSON."""

    def build_dataset(self, img_path, mode="train", batch=None):
        stride = max(int(unwrap_model(self.model).stride.max()), 32)
        return _build_dataset(self.args, img_path, mode, batch, self.data, stride, rect=mode == "val")


class CvatDetectionValidator(DetectionValidator):
    """Валидатор YOLO Detection, который читает разметку из CVAT JSON."""

    def build_dataset(self, img_path, mode="val", batch=None):
        return _build_dataset(self.args, img_path, mode, batch, self.data, self.stride)
