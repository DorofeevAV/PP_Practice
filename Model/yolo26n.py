"""YOLO26n для входа 640×352 и пяти классов."""

import torch
from torch import nn
from torch.nn import functional as F


class _Conv(nn.Module):
    """Свёртка с объединённой BatchNorm и необязательной SiLU.

    Параметры `source` и `target` задают число входных и выходных
    каналов, `kernel` и `stride` — размер ядра и шаг. Дополнение
    `kernel // 2` сохраняет высоту и ширину при нечётном ядре и
    единичном шаге. `groups` делит каналы на группы свёртки.
    Параметр `activate` включает SiLU после свёртки.

    При загрузке готовых весов параметры BatchNorm уже включены
    в коэффициенты и смещение свёртки.
    """

    def __init__(self, source, target, kernel=1, stride=1, *, groups=1,
                 activate=True):
        super().__init__()
        self.conv = nn.Conv2d(
            source, target, kernel, stride, kernel // 2, groups=groups
        )
        self.act = nn.SiLU(inplace=True) if activate else nn.Identity()

    def forward(self, x):
        """Преобразует карту NCHW из `source` в `target` каналов."""
        return self.act(self.conv(x))


class _Bottleneck(nn.Module):
    """Остаточный блок из двух свёрток 3×3.

    Первая свёртка переводит карту из `channels` в `hidden`
    каналов. Вторая возвращает исходное число каналов, чтобы её
    результат можно было поэлементно сложить со входом. Число
    промежуточных каналов задаёт вычислительную стоимость блока.
    """

    def __init__(self, channels, hidden):
        super().__init__()
        self.cv1 = _Conv(channels, hidden, 3)
        self.cv2 = _Conv(hidden, channels, 3)

    def forward(self, x):
        """Складывает преобразованные признаки с исходной картой."""
        return x + self.cv2(self.cv1(x))


class _C3k(nn.Module):
    """Объединяет две ветки обработки карты признаков.

    Каждая ветка свёрткой 1×1 переводит вход в `channels // 2`
    каналов. Первая ветка последовательно пропускает карту через
    два остаточных блока, вторая передаёт карту после начальной
    свёртки. Итоговая свёртка 1×1 смешивает каналы обеих веток.
    Пространственный размер и число выходных каналов сохраняются.
    """

    def __init__(self, channels):
        super().__init__()
        hidden = channels // 2
        self.cv1 = _Conv(channels, hidden)
        self.cv2 = _Conv(channels, hidden)
        self.cv3 = _Conv(2 * hidden, channels)
        self.m = nn.Sequential(
            _Bottleneck(hidden, hidden), _Bottleneck(hidden, hidden)
        )

    def forward(self, x):
        """Соединяет углублённые признаки с короткой веткой."""
        return self.cv3(torch.cat((self.m(self.cv1(x)), self.cv2(x)), 1))


class _Attention(nn.Module):
    """Сопоставляет признаки в разных точках карты через внимание.

    Из входной карты NCHW с `channels` каналов строятся запросы,
    ключи и значения. `heads` делит каналы между головами, а
    `head_size` задаёт ширину вектора значений для одной головы.
    Запрос и ключ имеют ширину `key_size`. Раскладка на H×W
    позиций позволяет вычислить связи по всей карте.

    Множитель `scale` нормирует скалярные произведения запросов
    и ключей перед softmax. По полученным весам смешиваются
    значения. Поканальная свёртка 3×3 добавляет локальную позиционную
    информацию. Выходная свёртка сохраняет форму входной карты.
    """

    def __init__(self, channels):
        super().__init__()
        self.heads = max(channels // 64, 1)
        self.head_size = channels // self.heads
        self.key_size = self.head_size // 2
        self.scale = self.key_size ** -0.5
        self.qkv = _Conv(channels, 2 * channels, activate=False)
        self.pe = _Conv(channels, channels, 3, groups=channels,
                        activate=False)
        self.proj = _Conv(channels, channels, activate=False)

    def forward(self, x):
        """Смешивает пространственные признаки и добавляет положение."""
        batch, channels, height, width = x.shape
        # Последняя ось объединяет строки и столбцы карты признаков.
        qkv = self.qkv(x).reshape(batch, self.heads, -1, height * width)
        query, key, value = qkv.split(
            (self.key_size, self.key_size, self.head_size), dim=2
        )
        weights = ((query * self.scale).transpose(-2, -1) @ key).softmax(-1)
        attended = (value @ weights.transpose(-2, -1)).reshape_as(x)
        position = self.pe(value.reshape(batch, channels, height, width))
        return self.proj(attended + position)


class _PSABlock(nn.Module):
    """Последовательно уточняет пространственные и канальные признаки.

    Внимание связывает позиции на карте. Затем две свёртки 1×1
    перемешивают каналы в каждой позиции, расширяя представление
    до `2 * channels` и возвращая его к `channels`. Обе операции
    имеют остаточное сложение. На выходе форма NCHW сохраняется.
    """

    def __init__(self, channels):
        super().__init__()
        self.attn = _Attention(channels)
        self.ffn = nn.Sequential(
            _Conv(channels, 2 * channels),
            _Conv(2 * channels, channels, activate=False),
        )

    def forward(self, x):
        """Добавляет к карте результат внимания и канального блока."""
        x = x + self.attn(x)
        return x + self.ffn(x)


class _C3k2(nn.Module):
    """Объединяет исходные и уточнённые признаки в одном блоке.

    Свёртка 1×1 переводит `source` каналов в две группы шириной
    `int(target * expansion)`. `kind` задаёт обработку второй
    группы. Для `c3k` используется двухветочный блок, для `psa`
    — остаточный блок и внимание, для `bottleneck` — остаточный
    блок из двух свёрток 3×3.

    Обе исходные группы и результат обработки соединяются по
    каналам. Итоговая свёртка возвращает `target` каналов при
    тех же высоте и ширине.
    """

    def __init__(self, source, target, kind, expansion=0.5):
        super().__init__()
        hidden = int(target * expansion)
        self.cv1 = _Conv(source, 2 * hidden)
        self.cv2 = _Conv(3 * hidden, target)
        if kind == "c3k":
            block = _C3k(hidden)
        elif kind == "psa":
            block = nn.Sequential(
                _Bottleneck(hidden, hidden // 2), _PSABlock(hidden)
            )
        else:
            block = _Bottleneck(hidden, hidden // 2)
        self.m = nn.ModuleList([block])

    def forward(self, x):
        """Объединяет две группы каналов и уточнение второй группы."""
        first, second = self.cv1(x).chunk(2, dim=1)
        third = self.m[0](second)
        return self.cv2(torch.cat((first, second, third), dim=1))


class _SPPF(nn.Module):
    """Собирает локальный контекст из нескольких размеров окна.

    Первая свёртка уменьшает `channels` вдвое. Три прохода
    максимального пулинга 5×5 дают эффективные окна 5×5, 9×9 и
    13×13. При шаге 1 и дополнении 2 размеры карты сохраняются.

    Карта после свёртки и три карты после пулинга соединяются
    по каналам. Выходная свёртка возвращает `channels` каналов,
    затем результат складывается с исходной картой.
    """

    def __init__(self, channels):
        super().__init__()
        self.cv1 = _Conv(channels, channels // 2, activate=False)
        self.cv2 = _Conv(2 * channels, channels)
        self.pool = nn.MaxPool2d(5, stride=1, padding=2)

    def forward(self, x):
        """Объединяет признаки с разным охватом соседних позиций."""
        levels = [self.cv1(x)]
        for _ in range(3):
            levels.append(self.pool(levels[-1]))
        return x + self.cv2(torch.cat(levels, dim=1))


class _C2PSA(nn.Module):
    """Применяет внимание к половине каналов карты признаков.

    Входная свёртка 1×1 сохраняет `channels` каналов. После неё
    карта делится пополам, и только вторая группа проходит через
    PSA. Это сокращает объём вычислений внимания. Обе группы
    соединяются, а выходная свёртка 1×1 смешивает их каналы.
    """

    def __init__(self, channels):
        super().__init__()
        self.cv1 = _Conv(channels, channels)
        self.cv2 = _Conv(channels, channels)
        self.m = nn.Sequential(_PSABlock(channels // 2))

    def forward(self, x):
        """Объединяет прямую ветку и ветку с вниманием."""
        first, second = self.cv1(x).chunk(2, dim=1)
        return self.cv2(torch.cat((first, self.m(second)), dim=1))


class _OneToOne(nn.Module):
    """Декодирует детекции колец из трёх карт признаков без NMS.

    `height` и `width` задают размер входа детектора. Карты P3,
    P4 и P5 содержат 64, 128 и 256 каналов и соответствуют шагам
    8, 16 и 32. Для входа 352×640 их размеры составляют 44×80,
    22×40 и 11×20. Центры всех 4620 позиций и их шаги
    вычисляются один раз и переносятся вместе с моделью.

    Ветка рамок предсказывает расстояния от центра до четырёх
    сторон в единицах шага. Ветка классификации возвращает по
    `classes` оценок на позицию. После sigmoid два отбора Top-K
    находят лучшие пары «позиция, класс». `max_detections`
    задаёт размер отбора. Координаты декодируются только у
    отобранных кандидатов. Выход [1, K, 6] содержит пиксельные
    xyxy, уверенность и индекс класса.
    """

    def __init__(self, height, width, classes, max_detections):
        super().__init__()
        self.classes = classes
        self.max_detections = max_detections
        channels = (64, 128, 256)
        # В ветке классификации сохраняем 80 скрытых каналов.
        self.one2one_cv2 = nn.ModuleList(
            nn.Sequential(_Conv(c, 16, 3), _Conv(16, 16, 3),
                          nn.Conv2d(16, 4, 1))
            for c in channels
        )
        self.one2one_cv3 = nn.ModuleList(
            nn.Sequential(
                nn.Sequential(_Conv(c, c, 3, groups=c), _Conv(c, 80)),
                nn.Sequential(_Conv(80, 80, 3, groups=80), _Conv(80, 80)),
                nn.Conv2d(80, classes, 1),
            )
            for c in channels
        )

        # Центры ячеек и шаг фиксированы для трёх карт признаков.
        grids, strides = [], []
        for stride in (8, 16, 32):
            rows = torch.arange(height // stride, dtype=torch.float32)
            cols = torch.arange(width // stride, dtype=torch.float32)
            row, col = torch.meshgrid(rows, cols, indexing="ij")
            grids.append(torch.stack((col, row), dim=-1).reshape(-1, 2) + .5)
            strides.append(torch.full((row.numel(), 1), float(stride)))
        self.register_buffer("grid", torch.cat(grids), persistent=False)
        self.register_buffer("strides", torch.cat(strides), persistent=False)

    def raw(self, features):
        """Возвращает расстояния и логиты для всех позиций батча."""
        boxes = [box(x).flatten(2) for box, x in
                 zip(self.one2one_cv2, features)]
        scores = [cls(x).flatten(2) for cls, x in
                  zip(self.one2one_cv3, features)]
        return torch.cat(boxes, 2).transpose(1, 2), torch.cat(
            scores, 2
        ).transpose(1, 2)

    def decode(self, distances, logits):
        """Возвращает лучшие детекции каждого кадра батча."""
        scores = logits.sigmoid()

        # Сначала выбираем позиции, затем лучшие пары «позиция, класс».
        candidates = scores.amax(dim=2).topk(self.max_detections).indices
        selected = scores.gather(
            1, candidates.unsqueeze(2).expand(-1, -1, self.classes)
        )
        values, indices = selected.flatten(1).topk(self.max_detections)
        anchors = candidates.gather(1, indices // self.classes)
        classes = (indices % self.classes).float()

        # Декодируем координаты только для выбранных рамок.
        centers = self.grid[anchors]
        selected = distances.gather(1, anchors.unsqueeze(2).expand(-1, -1, 4))
        left, right = selected.chunk(2, dim=2)
        corners = torch.cat((centers - left, centers + right), dim=2)
        corners = corners * self.strides[anchors]
        return torch.cat((corners, values[..., None], classes[..., None]), 2)

    def forward(self, features):
        """Отбирает кандидатов и возвращает их рамки и классы."""
        return self.decode(*self.raw(features))


class Yolo26nRings(nn.Module):
    """YOLO26n для инференса на кадрах проекта размером 640×352.

    `input_shape` задаёт один кадр в формате NCHW [1, 3, 352, 640].
    Три канала идут в порядке RGB, значения пикселей представлены
    числами с плавающей точкой в диапазоне от 0 до 1.

    Основная сеть извлекает признаки P3, P4 и P5. Затем признаки
    объединяются сначала от грубых карт к детальным, потом от
    детальных к грубым. Голова one-to-one использует все три
    масштаба. `class_names` задаёт порядок классов на выходе.

    После загрузки весов детектор возвращает `max_detections`
    кандидатов. Строка результата содержит [x1, y1, x2, y2,
    уверенность, индекс класса]. Координаты относятся к входному
    кадру. Порог уверенности применяется при отображении
    результатов в ноутбуке.
    """

    input_shape = (1, 3, 352, 640)
    max_detections = 300

    def __init__(self, class_names):
        super().__init__()
        self.class_names = tuple(class_names)
        if not self.class_names or len(set(self.class_names)) != len(
            self.class_names
        ):
            raise ValueError("Укажите непустой список уникальных классов.")
        self.stem = nn.Sequential(
            _Conv(3, 16, 3, 2),
            _Conv(16, 32, 3, 2),
            _C3k2(32, 64, "bottleneck", 0.25),
            _Conv(64, 64, 3, 2),
            _C3k2(64, 128, "bottleneck", 0.25),
        )
        self.backbone_p4 = nn.Sequential(
            _Conv(128, 128, 3, 2), _C3k2(128, 128, "c3k")
        )
        self.backbone_p5 = nn.Sequential(
            _Conv(128, 256, 3, 2),
            _C3k2(256, 256, "c3k"),
            _SPPF(256),
            _C2PSA(256),
        )
        self.top_p4 = _C3k2(384, 128, "c3k")
        self.top_p3 = _C3k2(256, 64, "c3k")
        self.down_p3 = _Conv(64, 64, 3, 2)
        self.bottom_p4 = _C3k2(192, 128, "c3k")
        self.down_p4 = _Conv(128, 128, 3, 2)
        self.bottom_p5 = _C3k2(384, 256, "psa")
        self.head = _OneToOne(
            *self.input_shape[2:], len(self.class_names), self.max_detections
        )
        self.requires_grad_(False).eval()

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        """Возвращает пиксельные xyxy, уверенность и индекс класса."""
        if tuple(image.shape) != self.input_shape:
            raise ValueError(f"Ожидается тензор RGB {self.input_shape}")
        return self.head(self._features(image))

    def _features(self, image):
        """Строит три карты признаков для обучения и инференса."""
        # Признаки P3, P4, P5 соответствуют шагам 8, 16 и 32.
        p3 = self.stem(image)
        p4 = self.backbone_p4(p3)
        p5 = self.backbone_p5(p4)
        # Передаём контекст с грубых карт на карты с мелкой сеткой.
        up_p5 = F.interpolate(p5, scale_factor=2, mode="nearest")
        top_p4 = self.top_p4(torch.cat((up_p5, p4), dim=1))
        up_p4 = F.interpolate(top_p4, scale_factor=2, mode="nearest")
        out_p3 = self.top_p3(torch.cat((up_p4, p3), dim=1))
        # Возвращаем уточнённые признаки в карты меньшего разрешения.
        out_p4 = self.bottom_p4(torch.cat((self.down_p3(out_p3), top_p4), 1))
        out_p5 = self.bottom_p5(torch.cat((self.down_p4(out_p4), p5), 1))
        return out_p3, out_p4, out_p5
