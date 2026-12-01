"""Обучение YOLO26n на COCO Detection из CVAT средствами PyTorch."""

import errno
import json
import math
import sys
from pathlib import Path
from shutil import move
from tempfile import TemporaryDirectory
from time import perf_counter

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval
from torch.utils.data import DataLoader, Dataset

from .yolo26n import Yolo26nRings, _Conv


class CvatDataset(Dataset):
    """Читает JPEG и рамки одной выборки из общей разметки CVAT.

    Координаты COCO (x, y, ширина, высота) переводятся в xyxy.
    Изображение и рамки преобразуются одной геометрией к входу
    640×352. Фоновые кадры возвращаются с пустым списком рамок.
    """

    def __init__(self, root, split):
        self.root = Path(root).resolve()
        annotation_path = self.root / "annotations_cvat.json"
        with annotation_path.open(encoding="utf-8") as file:
            coco = json.load(file)

        names = Yolo26nRings.class_names
        categories = {item["id"]: item["name"] for item in coco["categories"]}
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
        out_h, out_w = Yolo26nRings.input_shape[2:]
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


def make_loader(dataset_dir, split, batch_size, device, workers=0):
    """Создаёт батчи RGB в uint8 и перемешивает только train."""
    return DataLoader(
        CvatDataset(dataset_dir, split),
        batch_size=batch_size,
        shuffle=split == "train",
        collate_fn=_collate,
        num_workers=workers,
        persistent_workers=workers > 0,
        pin_memory=device.type == "cuda",
    )


class TrainableYolo26n(Yolo26nRings):
    """Вариант YOLO26n для обучения на батчах.

    Перед активацией свёрток BatchNorm стабилизирует обучение
    со случайных весов. Сеть возвращает расстояния и логиты
    формата [B, 4620, 4] и [B, 4620, 5] для вычисления потерь.
    При экспорте BatchNorm объединяется со свёртками.
    """

    def __init__(self):
        super().__init__()
        for block in tuple(self.modules()):
            if isinstance(block, _Conv):
                conv = block.conv
                norm = nn.BatchNorm2d(conv.out_channels)
                block.conv = nn.Sequential(conv, norm)

        # Низкая уверенность фона и положительные начальные размеры.
        for box_branch, class_branch in zip(
            self.head.one2one_cv2, self.head.one2one_cv3
        ):
            nn.init.constant_(box_branch[-1].bias, 1.0)
            nn.init.constant_(class_branch[-1].bias, math.log(0.01 / 0.99))
        self.requires_grad_(True).train()

    def forward(self, images):
        """Обрабатывает батч RGB и возвращает предсказания до Top-K."""
        return self.head.raw(self._features(images))

    @torch.no_grad()
    def initialize_from_best(self, weights_path):
        """Восстанавливает обучаемую модель из весов для инференса.

        Свёртки уже содержат вклад BatchNorm. Нормализация начинает
        с тождественного преобразования в режиме инференса.
        """
        weights = torch.load(
            weights_path, map_location="cpu", weights_only=True
        )
        for name, block in self.named_modules():
            if not isinstance(block, _Conv):
                continue
            _, norm = block.conv
            prefix = f"{name}.conv."
            for key in ("weight", "bias"):
                weights[f"{prefix}0.{key}"] = weights.pop(prefix + key)
            weights[prefix + "1.weight"] = torch.full_like(
                norm.weight, math.sqrt(1 + norm.eps)
            )
            weights[prefix + "1.bias"] = torch.zeros_like(norm.bias)
            weights[prefix + "1.running_mean"] = torch.zeros_like(
                norm.running_mean
            )
            weights[prefix + "1.running_var"] = torch.ones_like(
                norm.running_var
            )
            weights[prefix + "1.num_batches_tracked"] = torch.zeros_like(
                norm.num_batches_tracked
            )
        self.load_state_dict(weights, strict=True)

    @torch.no_grad()
    def inference_weights(self):
        """Возвращает CPU-веса для строгой загрузки в Yolo26nRings."""
        weights = {
            key: value.detach().cpu().clone()
            for key, value in self.state_dict().items()
        }
        for name, block in self.named_modules():
            if isinstance(block, _Conv):
                conv, norm = block.conv
                # Слияние использует накопленные статистики BatchNorm.
                fused = fuse_conv_bn_eval(conv.eval(), norm.eval())
                prefix = f"{name}.conv."
                for key in tuple(weights):
                    if key.startswith(prefix):
                        del weights[key]
                weights[prefix + "weight"] = fused.weight.detach().cpu()
                weights[prefix + "bias"] = fused.bias.detach().cpu()
                conv.train(block.training)
                norm.train(block.training)
        return weights


def _iou(first, second):
    """Вычисляет IoU пар рамок xyxy с поддержкой broadcasting."""
    near = torch.maximum(first[..., :2], second[..., :2])
    far = torch.minimum(first[..., 2:], second[..., 2:])
    intersection = (far - near).clamp_min(0).prod(dim=-1)
    area_first = (first[..., 2:] - first[..., :2]).clamp_min(0).prod(dim=-1)
    area_second = (second[..., 2:] - second[..., :2]).clamp_min(0).prod(dim=-1)
    return intersection / (area_first + area_second - intersection).clamp_min(
        1e-6
    )


@torch.no_grad()
def _match(centers, predicted, logits, boxes, labels):
    """Назначает каждой рамке одну свободную позицию сетки."""
    used = torch.zeros_like(logits[..., 0], dtype=torch.bool)
    indices = []
    for target, label in zip(boxes.unbind(1), labels.unbind(1)):
        low, high = target[:, None, :2], target[:, None, 2:]
        delta = (centers - (low + high) / 2).square().sum(dim=-1)
        inside = ((centers >= low) & (centers <= high)).all(dim=-1)
        valid = inside & ~used

        # Качество класса и рамки определяет позицию внутри объекта.
        class_index = label.clamp_min(0)[:, None, None].expand(
            -1, logits.shape[1], 1
        )
        probability = logits.gather(2, class_index).squeeze(2).sigmoid()
        overlap = _iou(predicted, target[:, None, :])
        quality = probability.sqrt() * overlap.pow(6)
        quality += 1e-6 / (1 + delta)
        # Для мелких рамок без центра сетки берём ближайшую позицию.
        score = torch.where(
            valid.any(dim=1, keepdim=True),
            quality.masked_fill(~valid, -torch.inf),
            (-delta).masked_fill(used, -torch.inf),
        )
        index = score.argmax(dim=1, keepdim=True)
        indices.append(index)
        used.scatter_(1, index, (label >= 0)[:, None] | used.gather(1, index))
    return torch.cat(indices, dim=1)


def detection_loss(
    head, distances, logits, boxes, labels, *, components=False
):
    """Считает суммарные потери и по запросу возвращает их слагаемые."""
    # Декодирование, назначение и loss считаются в FP32 даже при AMP.
    distances, logits = distances.float(), logits.float()
    centers = head.grid.float() * head.strides.float()
    strides = head.strides.float()
    left, right = (distances * strides).chunk(2, dim=-1)
    predicted = torch.cat((centers - left, centers + right), dim=-1)
    matched = _match(centers, predicted, logits, boxes, labels)
    foreground = labels >= 0
    normalizer = foreground.sum().clamp_min(1)

    class_targets = torch.zeros_like(logits).flatten(1)
    flat_index = matched * head.classes + labels.clamp_min(0)
    class_targets.scatter_add_(1, flat_index, foreground.float())
    class_targets = class_targets.reshape_as(logits)
    bce = F.binary_cross_entropy_with_logits(
        logits, class_targets, reduction="none"
    )
    probability = logits.sigmoid()
    error = torch.where(class_targets.bool(), 1 - probability, probability)
    alpha = torch.where(class_targets.bool(), 0.25, 0.75)
    classification = (alpha * error.square() * bce).sum() / normalizer

    chosen = predicted.gather(1, matched.unsqueeze(2).expand(-1, -1, 4))
    overlap = _iou(chosen, boxes)
    scale = strides[matched]
    coordinates = F.smooth_l1_loss(
        chosen / scale, boxes / scale, reduction="none"
    ).mean(dim=-1)
    regression = ((1 - overlap + coordinates) * foreground).sum() / normalizer
    box_loss = 2.0 * regression
    loss = classification + box_loss
    if components:
        return loss, classification.detach(), box_loss.detach()
    return loss


def run_epoch(
    model, loader, device, amp_dtype, *, optimizer=None, scaler=None,
    progress=None,
):
    """Выполняет одну эпоху обучения или один проход валидации.

    Возвращает средние потери. При наличии progress передаёт номер
    батча, число батчей и кадров, длительность и средние потери.
    """
    training = optimizer is not None
    model.train(training)
    amp = amp_dtype is not None
    totals = torch.zeros(3, device=device, dtype=torch.float32)
    batch_count = len(loader)
    if batch_count == 0:
        raise ValueError("В выборке нет батчей.")
    seen = 0
    started = last_update = perf_counter()
    for batch, (images, boxes, labels) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=amp).float().div_(255)
        boxes = boxes.to(device, non_blocking=amp)
        labels = labels.to(device, non_blocking=amp)
        with torch.set_grad_enabled(training):
            with torch.autocast(device.type, dtype=amp_dtype, enabled=amp):
                distances, logits = model(images)
            loss, class_loss, box_loss = detection_loss(
                model.head, distances, logits, boxes, labels, components=True
            )
            if training:
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
        totals += torch.stack((loss.detach(), class_loss, box_loss)) * len(
            images
        )
        seen += len(images)
        # Передаём промежуточные данные не чаще раза в две секунды.
        refresh = progress is not None and (
            batch == 1 or perf_counter() - last_update >= 2
        )
        if batch == batch_count or refresh:
            values = (totals / seen).tolist()
            if not all(map(math.isfinite, values)):
                raise FloatingPointError(f"Неконечные потери в батче {batch}.")
            stats = dict(zip(("loss", "class_loss", "box_loss"), values))
            if progress is not None:
                last_update = perf_counter()
                elapsed = last_update - started
                progress(batch, batch_count, seen, elapsed, stats)
    return stats


def _save_checkpoint(state, path):
    """Заменяет файл чекпоинта после завершения записи."""
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def latest_checkpoint(train_dir):
    """Возвращает путь к чекпоинту с наибольшим номером эпохи."""
    checkpoints = {
        int(path.stem[6:]): path for path in Path(train_dir).glob("epoch_*.pt")
        if path.is_file() and path.stem[6:].isdigit()
    }
    if not checkpoints:
        raise FileNotFoundError(f"В {train_dir} нет сохранённых эпох.")
    return checkpoints[max(checkpoints)]


def prepare_training(model, device, learning_rate):
    """Настраивает AdamW и смешанную точность для устройства."""
    model.to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate)
    amp_dtype = None
    if device.type == "cuda":
        # BF16 имеет больший диапазон и не требует масштабирования loss.
        with torch.cuda.device(device):
            if torch.cuda.is_bf16_supported():
                amp_dtype = torch.bfloat16
            else:
                amp_dtype = torch.float16
    scaler = torch.amp.GradScaler(
        device.type, enabled=amp_dtype == torch.float16, init_scale=1024.0
    )
    return optimizer, scaler, amp_dtype


def load_training_checkpoint(train_dir, model, optimizer, scaler):
    """Восстанавливает параметры обучения и возвращает историю эпох."""
    state = torch.load(
        latest_checkpoint(train_dir), map_location="cpu", weights_only=True
    )
    model.load_state_dict(state["model"])
    optimizer.load_state_dict(state["optimizer"])
    if state["scaler"]:
        scaler.load_state_dict(state["scaler"])
    return state["history"]


def save_training_checkpoint(
    train_dir, best_path, model, optimizer, scaler, history, *, save_best
):
    """Сохраняет отдельный чекпоинт эпохи и лучшие веса инференса."""
    train_dir = Path(train_dir)
    epoch = history[-1]["epoch"]
    if save_best:
        _save_checkpoint(model.inference_weights(), Path(best_path))
    _save_checkpoint(
        {
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "scaler": scaler.state_dict(),
            "history": history,
        },
        train_dir / f"epoch_{epoch:03d}.pt",
    )


def load_inference_model(weights_path, device):
    """Загружает веса лучшей эпохи в детектор для инференса."""
    model = Yolo26nRings()
    weights = torch.load(weights_path, map_location="cpu", weights_only=True)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval()


@torch.inference_mode()
def evaluate(weights_path, loader, device, threshold=0.25):
    """Считает precision, recall и mAP50 на отложенных кадрах.

    AP50 использует все 300 кандидатов на изображение, упорядоченных
    по уверенности для каждого класса. Precision и recall выводятся
    для заданного порога уверенности. IoU совпадения равен 0,5.
    """
    model = load_inference_model(weights_path, device)
    class_count = len(model.class_names)
    observations = [[] for _ in range(class_count)]
    totals = np.zeros(class_count, dtype=np.int64)
    count = 0
    for images, boxes, labels in loader:
        images = images.to(device).float().div_(255)
        detections = model.head(model._features(images)).cpu()
        count += len(images)
        for predicted, target_boxes, target_labels in zip(
            detections, boxes, labels
        ):
            valid = target_labels >= 0
            target_boxes = target_boxes[valid]
            target_labels = target_labels[valid]
            totals += np.bincount(target_labels.numpy(), minlength=class_count)
            classes = predicted[:, 5].long()
            matched = np.zeros(len(predicted), dtype=np.bool_)
            if len(target_labels):
                same_class = classes[:, None] == target_labels
                overlaps = (
                    _iou(predicted[:, None, :4], target_boxes) * same_class
                ).numpy()
                for index in np.flatnonzero(overlaps.max(axis=1) >= 0.5):
                    best = overlaps[index].argmax()
                    if overlaps[index, best] >= 0.5:
                        matched[index] = True
                        overlaps[:, best] = 0.0
            for label, score, hit in zip(
                classes.tolist(), predicted[:, 4].tolist(), matched.tolist()
            ):
                observations[label].append((score, hit))

    aps, predicted_count, hits = [], 0, 0
    recall_grid = np.linspace(0, 1, 101)
    for rows, total in zip(observations, totals):
        if rows:
            scores, correct = np.array(
                sorted(rows, key=lambda row: row[0], reverse=True)
            ).T
        else:
            scores, correct = np.empty(0), np.empty(0)
        selected = scores >= threshold
        predicted_count += int(selected.sum())
        hits += int(correct[selected].sum())
        if total:
            recall = correct.cumsum() / total
            precision = correct.cumsum() / np.arange(1, len(correct) + 1)
            aps.append(np.mean([
                precision[recall >= value].max(initial=0)
                for value in recall_grid
            ]))
    return {
        "Кадры": count,
        "Объекты": int(totals.sum()),
        "Порог": threshold,
        "Precision": hits / max(predicted_count, 1),
        "Recall": hits / max(totals.sum(), 1),
        "mAP50": float(np.mean(aps)) if aps else 0.0,
    }


def draw_boxes(frame, boxes, labels, class_names, scores=None, y_offset=0):
    """Рисует рамки xyxy на кадре BGR и возвращает число рамок.

    Смещение по вертикали возвращает координаты с обрезанного входа
    модели к исходному видео. Для эталонной разметки scores не нужны.
    """
    colors = ((45, 55, 240), (65, 215, 75), (245, 145, 55),
              (30, 220, 240), (210, 95, 245))  # Цвета классов в BGR.
    height, width = frame.shape[:2]
    bounds = (width - 1, height - 1) * 2
    count = 0
    for index, (box, label) in enumerate(zip(boxes, labels)):
        coords = np.asarray(box) + (0, y_offset, 0, y_offset)
        x1, y1, x2, y2 = np.rint(np.clip(coords, 0, bounds)).astype(int)
        if x2 <= x1 or y2 <= y1:
            continue
        label = int(label)
        color = colors[label]
        caption = class_names[label]
        if scores is not None:
            caption += f" {scores[index]:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        position = (x1, max(16, y1 - 5))
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, caption, position, font, 0.55, (0, 0, 0), 3)
        cv2.putText(frame, caption, position, font, 0.55, color, 1)
        count += 1
    return count


@torch.inference_mode()
def write_annotated_video(
    model, source, destination, threshold=0.25, *, progress=None
):
    """Записывает MP4 с рамками в размере исходного видео.

    Возвращает число обработанных кадров и нарисованных рамок.
    Частота кадров сохраняется, видео кодируется в H.264.
    Обработчик progress получает число записанных и общее число кадров.
    Если длина видео неизвестна, общее число передаётся как None.
    """
    destination = Path(destination)
    device = model.head.grid.device
    _, _, input_height, input_width = model.input_shape
    frames = detections = 0
    with TemporaryDirectory(prefix="yolo26n_video_") as scratch:
        temporary = Path(scratch) / destination.name
        capture = cv2.VideoCapture(str(source))
        writer = None
        try:
            fps = capture.get(cv2.CAP_PROP_FPS)
            width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
            height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
            if not capture.isOpened() or not math.isfinite(fps) or fps <= 0:
                raise RuntimeError(f"Не удалось открыть видео — {source}")
            if width != input_width or height not in (input_height, 360):
                size = f"{width}×{height}"
                raise ValueError(f"Неожиданный размер видео — {size}")

            # У кадра 640×360 срезаем по 4 строки, как на плате.
            top = (height - input_height) // 2
            # На Windows H.264 кодируется через Media Foundation.
            backend = cv2.CAP_MSMF if sys.platform == "win32" else cv2.CAP_ANY
            writer = cv2.VideoWriter(
                str(temporary), backend, cv2.VideoWriter_fourcc(*"avc1"),
                fps, (width, height),
            )
            if not writer.isOpened():
                raise RuntimeError(
                    "OpenCV не смог открыть MP4 с кодеком H.264."
                )

            if progress is not None:
                frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
                total = (
                    int(frame_count)
                    if math.isfinite(frame_count) and frame_count >= 1
                    else None
                )
                progress(0, total)

            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(
                    frame[top:top + input_height], cv2.COLOR_BGR2RGB
                )
                image = torch.from_numpy(rgb).permute(2, 0, 1).unsqueeze(0)
                image = image.to(
                    device=device, dtype=torch.float32,
                    memory_format=torch.contiguous_format,
                ).div_(255)
                result = model(image)[0]
                visible = result[result[:, 4] >= threshold].cpu().numpy()
                count = draw_boxes(
                    frame, visible[:, :4], visible[:, 5], model.class_names,
                    visible[:, 4], y_offset=top,
                )
                writer.write(frame)
                frames += 1
                detections += count
                if progress is not None:
                    progress(frames, total)
        finally:
            capture.release()
            if writer is not None:
                writer.release()
        if not frames:
            raise RuntimeError("В видео не удалось прочитать ни одного кадра.")
        destination.parent.mkdir(parents=True, exist_ok=True)
        try:
            temporary.replace(destination)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            move(temporary, destination)
    return frames, detections
