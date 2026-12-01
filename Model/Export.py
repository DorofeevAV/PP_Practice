"""Экспорт YOLO26n в ONNX для конвертера TPU-MLIR."""

import json
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch

from .Train import load_inference_model


class ExportHead(torch.nn.Module):
    """Выдаёт расстояния до сторон и вероятности классов до Top-K."""

    def __init__(self, detector):
        super().__init__()
        self.detector = detector

    def forward(self, images):
        """Возвращает карты в формате [батч, канал, позиция]."""
        features = self.detector._features(images)
        distances, logits = self.detector.head.raw(features)
        return (
            distances.transpose(1, 2).contiguous(),
            logits.sigmoid().transpose(1, 2).contiguous(),
        )


def export_onnx(weights_path, onnx_path, class_names) -> Path:
    """Сохраняет лучшие веса в одном ONNX-файле с метаданными классов."""
    cpu = torch.device("cpu")
    detector = load_inference_model(weights_path, cpu, class_names=class_names)
    model = ExportHead(detector).eval()
    input_shape = detector.input_shape
    output_names = ["box_distances", "class_probabilities"]

    # Opset 17 соответствует версии TPU-MLIR на целевой платформе.
    with BytesIO() as buffer, torch.no_grad():
        torch.onnx.export(
            model, torch.zeros(input_shape, dtype=torch.float32), buffer,
            dynamo=False, opset_version=17, external_data=False,
            input_names=["images"], output_names=output_names,
        )
        graph = onnx.load_model_from_string(buffer.getvalue())
    onnx.helper.set_model_props(graph, {
        "class_names": json.dumps(detector.class_names, ensure_ascii=False),
    })

    # Промежуточный файл лежит рядом с проектом до завершения записи.
    destination = Path(onnx_path).resolve()
    destination.parent.mkdir(parents=True, exist_ok=True)
    workspace = Path(__file__).resolve().parents[2]
    with TemporaryDirectory(prefix="pp-onnx-", dir=workspace) as temporary:
        staged = Path(temporary) / destination.name
        staged.write_bytes(graph.SerializeToString())
        staged.replace(destination)
    return destination
