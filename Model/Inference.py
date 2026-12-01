"""Подготавливает кадры сравнения и записывает видео с рамками."""

import errno
import math
import sys
from pathlib import Path
from shutil import move
from tempfile import TemporaryDirectory

import cv2
import numpy as np
import torch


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
        color = colors[label % len(colors)]
        caption = class_names[label]
        if scores is not None:
            caption += f" {float(scores[index]):.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        position = (x1, max(16, y1 - 5))
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(frame, caption, position, font, 0.55, (0, 0, 0), 3)
        cv2.putText(frame, caption, position, font, 0.55, color, 1)
        count += 1
    return count


@torch.inference_mode()
def compare_with_cvat(detector, sample, threshold=0.25):
    """Возвращает два RGB-кадра с разметкой CVAT и предсказаниями."""
    image, boxes, labels = sample
    rgb = image.permute(1, 2, 0).numpy()
    reference = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    predicted = reference.copy()

    # Рамки CVAT и модели относятся к одному размеру входного кадра.
    draw_boxes(reference, boxes, labels, detector.class_names)
    device = detector.head.grid.device
    batch = image[None].to(device, dtype=torch.float32).div_(255)
    rows = detector(batch)[0]
    visible = rows[rows[:, 4] >= threshold].cpu().numpy()
    draw_boxes(
        predicted, visible[:, :4], visible[:, 5], detector.class_names,
        visible[:, 4],
    )
    return (
        cv2.cvtColor(reference, cv2.COLOR_BGR2RGB),
        cv2.cvtColor(predicted, cv2.COLOR_BGR2RGB),
    )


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
