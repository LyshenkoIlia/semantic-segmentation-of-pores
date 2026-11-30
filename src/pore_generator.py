# pylint: disable=no-member
"""Модуль для процедурной генерации изображений с порами."""

import random
from typing import Any

import cv2
import numpy as np

_WHITE_COLOR = 255
_BLACK_COLOR = 0
_BINARY_THRESHOLD = 127

_IMAGE_MARGIN_FACTOR = 0.1

_PORE_PLACEMENT_ATTEMPTS = 200
_MAX_TOTAL_ATTEMPTS_MULTIPLIER = 1

_MIN_DISTANCE_LARGE = 8
_MIN_DISTANCE_MEDIUM = 5
_MIN_DISTANCE_SMALL = 3

_MORPH_KERNEL_ELLIPSE_3X3 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
_MORPH_KERNEL_ELLIPSE_5X5 = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))


class BasePoreGenerator:
    """Генерирует бинарные изображения с реалистичными порами.

    Класс управляет всем процессом создания одного изображения: от генерации
    отдельных пор разного размера и формы до их размещения на холсте
    с учетом коллизий.

    Attributes:
        _width: Ширина генерируемых изображений.
        _height: Высота генерируемых изображений.
        _config: Словарь с полной конфигурацией.
    """

    def __init__(self, config: dict[str, Any]):
        """Инициализирует генератор пор.

        Args:
            config: Словарь конфигурации, содержащий `image_settings` и
                `pore_settings`.
        """
        image_settings = config.get("image_settings", {})
        self._width = image_settings.get("width", 512)
        self._height = image_settings.get("height", 512)
        self._config = config

    def generate_image(self) -> np.ndarray:
        """Создает одно изображение с порами всех сконфигурированных типов.

        Процесс идет последовательно: сначала размещаются большие поры,
        затем средние и малые.

        Returns:
            Сгенерированное изображение в виде NumPy массива.
        """
        image = np.full((self._height, self._width), _WHITE_COLOR, dtype=np.uint8)
        occupied_mask = np.zeros((self._height, self._width), dtype=bool)

        pore_categories = ["large_pores", "medium_pores", "small_pores"]
        for category in pore_categories:
            self._add_pores_of_category(image, occupied_mask, category)

        return image

    def _add_pores_of_category(
        self, image: np.ndarray, occupied_mask: np.ndarray, category: str
    ) -> None:
        """Добавляет на изображение поры указанной категории."""
        settings = self._config.get("pore_settings", {}).get(category, {})
        if not settings:
            print(f"Warning: No settings found for pore category '{category}'.")
            return

        count = random.randint(*settings.get("count_range", (0, 0)))
        current_radius_mean = settings.get("radius_mean", 10.0)

        placed_count = 0
        max_total_attempts = count * _MAX_TOTAL_ATTEMPTS_MULTIPLIER
        total_attempts = 0

        while placed_count < count and total_attempts < max_total_attempts:
            total_attempts += 1

            pore_canvas = self._generate_single_pore_canvas(
                settings, current_radius_mean
            )
            position = self._find_valid_placement(pore_canvas, occupied_mask, category)

            if position:
                x, y = position
                self._place_on_image(image, occupied_mask, pore_canvas, x, y)
                placed_count += 1
            elif placed_count < count * 0.5:
                current_radius_mean = max(3.0, current_radius_mean * 0.95)

    def _generate_single_pore_canvas(
        self, settings: dict[str, Any], radius_mean: float
    ) -> np.ndarray:
        """Создает холст с одной порой, применяя все трансформации."""
        std_dev = np.sqrt(radius_mean)
        min_r = max(3, int(radius_mean - 3 * std_dev))
        max_r = int(radius_mean + 3 * std_dev)
        radius = np.clip(np.random.poisson(lam=radius_mean), min_r, max_r)

        pore_type = random.choice(["smooth", "normal", "rough"])
        pore_canvas = self._create_realistic_pore(radius, pore_type)

        if settings.get("stretch_enabled", False):
            stretch_range = settings.get("stretch_factor_range", [1.0, 1.0])
            pore_canvas = self._apply_stretch(pore_canvas, stretch_range)

        if settings.get("rotation_enabled", False):
            angle = random.uniform(0, 360)
            pore_canvas = self._rotate_pore(pore_canvas, angle)

        return pore_canvas

    def _find_valid_placement(
        self, pore_canvas: np.ndarray, occupied_mask: np.ndarray, category: str
    ) -> tuple[int, int] | None:
        """Находит подходящие координаты для размещения поры."""
        margin_x = int(self._width * _IMAGE_MARGIN_FACTOR)
        margin_y = int(self._height * _IMAGE_MARGIN_FACTOR)
        canvas_center = pore_canvas.shape[0] // 2

        if (self._width - 2 * margin_x) <= 2 * canvas_center or (
            self._height - 2 * margin_y
        ) <= 2 * canvas_center:
            return None

        min_distance = self._get_min_distance_for_category(category)

        for _ in range(_PORE_PLACEMENT_ATTEMPTS):
            x = random.randint(
                margin_x + canvas_center, self._width - margin_x - canvas_center
            )
            y = random.randint(
                margin_y + canvas_center, self._height - margin_y - canvas_center
            )

            if self._can_place_pore(
                pore_canvas, occupied_mask, x, y, canvas_center, min_distance
            ):
                return x, y
        return None

    def _get_min_distance_for_category(self, category: str) -> int:
        """Возвращает минимально допустимое расстояние для категории пор."""
        if category == "large_pores":
            return _MIN_DISTANCE_LARGE
        if category == "medium_pores":
            return _MIN_DISTANCE_MEDIUM
        return _MIN_DISTANCE_SMALL

    def _apply_stretch(
        self, pore_canvas: np.ndarray, stretch_range: list[float]
    ) -> np.ndarray:
        """Растягивает холст с порой по случайной оси."""
        stretch_factor = random.uniform(*stretch_range)
        h, w = pore_canvas.shape

        if random.random() > 0.5:
            new_w, new_h = int(w * stretch_factor), h
        else:
            new_w, new_h = w, int(h * stretch_factor)

        stretched = cv2.resize(pore_canvas, (new_w, new_h), cv2.INTER_NEAREST)

        max_dim = max(new_h, new_w) + 4
        square_canvas = np.full((max_dim, max_dim), _WHITE_COLOR, np.uint8)

        y_off = (max_dim - new_h) // 2
        x_off = (max_dim - new_w) // 2

        square_canvas[y_off : y_off + new_h, x_off : x_off + new_w] = stretched

        return cv2.morphologyEx(
            square_canvas, cv2.MORPH_OPEN, _MORPH_KERNEL_ELLIPSE_3X3, iterations=1
        )

    def _rotate_pore(self, pore_canvas: np.ndarray, angle: float) -> np.ndarray:
        """Поворачивает холст с порой на заданный угол."""
        h, w = pore_canvas.shape
        center = (w // 2, h // 2)

        rot_mat = cv2.getRotationMatrix2D(center, angle, 1.0)
        rotated = cv2.warpAffine(
            pore_canvas,
            rot_mat,
            (w, h),
            flags=cv2.INTER_NEAREST,
            borderMode=cv2.BORDER_CONSTANT,
            borderValue=_WHITE_COLOR,
        )
        return cv2.morphologyEx(
            rotated, cv2.MORPH_OPEN, _MORPH_KERNEL_ELLIPSE_3X3, iterations=1
        )

    def _create_irregular_pore(
        self, radius: int, irregularity: float, spikiness: float, num_vertices: int
    ) -> np.ndarray:
        """Создает базовую неровную форму поры."""
        canvas_size = int(radius * 2.5)
        canvas = np.full((canvas_size, canvas_size), _WHITE_COLOR, np.uint8)
        center = canvas_size // 2

        angle_steps = [random.uniform(0.8, 1.2) for _ in range(num_vertices)]
        total_angle = sum(angle_steps)
        angle_steps = [s * 2 * np.pi / total_angle for s in angle_steps]

        points = []
        current_angle = 0
        for step in angle_steps:
            current_angle += step
            r_i = radius * (1 + random.uniform(-spikiness, spikiness))
            x = center + int(r_i * np.cos(current_angle))
            y = center + int(r_i * np.sin(current_angle))
            points.append([x, y])

        cv2.fillPoly(canvas, [np.array(points, dtype=np.int32)], _BLACK_COLOR)
        return cv2.morphologyEx(canvas, cv2.MORPH_CLOSE, _MORPH_KERNEL_ELLIPSE_3X3)

    def _create_realistic_pore(
        self, radius: int, pore_type: str = "normal"
    ) -> np.ndarray:
        """Создает неидеальную, "реалистичную" пору заданного типа."""
        if pore_type == "smooth":
            return self._create_irregular_pore(
                radius,
                irregularity=random.uniform(0.1, 0.25),
                spikiness=random.uniform(0.05, 0.15),
                num_vertices=random.randint(12, 20),
            )
        if pore_type == "rough":
            return self._create_irregular_pore(
                radius,
                irregularity=random.uniform(0.25, 0.4),
                spikiness=random.uniform(0.15, 0.3),
                num_vertices=random.randint(8, 14),
            )
        return self._create_irregular_pore(
            radius,
            irregularity=random.uniform(0.15, 0.3),
            spikiness=random.uniform(0.1, 0.2),
            num_vertices=random.randint(10, 16),
        )

    def _can_place_pore(
        self,
        pore_canvas: np.ndarray,
        occupied_mask: np.ndarray,
        x: int,
        y: int,
        canvas_center: int,
        min_distance: int,
    ) -> bool:
        """Проверяет, можно ли разместить пору без коллизий."""
        y_start = y - canvas_center
        x_start = x - canvas_center
        slice_y, slice_x, pore_mask = self._get_overlap_slices(
            pore_canvas, y_start, x_start
        )

        occupied_region = occupied_mask[slice_y, slice_x]

        if min_distance > 0:
            kernel_size = 2 * min_distance + 1
            kernel = cv2.getStructuringElement(
                cv2.MORPH_ELLIPSE, (kernel_size, kernel_size)
            )
            expanded_pore_mask = cv2.dilate(pore_mask.astype(np.uint8), kernel) > 0
        else:
            expanded_pore_mask = pore_mask

        return not np.any(occupied_region & expanded_pore_mask)

    def _place_on_image(
        self,
        image: np.ndarray,
        occupied_mask: np.ndarray,
        canvas: np.ndarray,
        x: int,
        y: int,
    ) -> None:
        """Размещает холст с порой на изображении и обновляет маску."""
        canvas_center = canvas.shape[0] // 2
        y_start = y - canvas_center
        x_start = x - canvas_center

        slice_y, slice_x, pore_mask = self._get_overlap_slices(canvas, y_start, x_start)

        image[slice_y, slice_x][pore_mask] = _BLACK_COLOR
        occupied_mask[slice_y, slice_x][pore_mask] = True

    def _get_overlap_slices(
        self, canvas: np.ndarray, y_start: int, x_start: int
    ) -> tuple[slice, slice, np.ndarray]:
        """Вычисляет срезы для области пересечения поры и изображения."""
        h, w = canvas.shape

        img_y_start = max(0, y_start)
        img_y_end = min(self._height, y_start + h)
        img_x_start = max(0, x_start)
        img_x_end = min(self._width, x_start + w)

        canv_y_start = img_y_start - y_start
        canv_y_end = img_y_end - y_start
        canv_x_start = img_x_start - x_start
        canv_x_end = img_x_end - x_start

        pore_slice = canvas[canv_y_start:canv_y_end, canv_x_start:canv_x_end]
        pore_mask = pore_slice == _BLACK_COLOR

        return (
            slice(img_y_start, img_y_end),
            slice(img_x_start, img_x_end),
            pore_mask,
        )


class PoreGenerator(BasePoreGenerator):
    """Generate isolated groups; overlap is measured against the smaller pore."""

    def generate_image(self):
        cfg = self._config.get("overlap_settings", {})
        target = float(cfg.get("target_area_percent", 15))
        tolerance = float(cfg.get("tolerance_percentage_points", 0.5))
        fraction = float(cfg.get("paired_fraction", 1.0))
        gap = int(cfg.get("group_gap_pixels", 3))
        if not 0 <= target <= 100 or tolerance < 0 or not 0 <= fraction <= 1 or gap < 0:
            raise ValueError("Invalid overlap settings")
        if cfg.get("area_reference", "smaller_pore") != "smaller_pore":
            raise ValueError("Only smaller_pore reference is supported")
        pores = []
        self.requested_counts = {}
        for category in ("large_pores", "medium_pores", "small_pores"):
            settings = self._config.get("pore_settings", {}).get(category, {})
            count = random.randint(*settings.get("count_range", [0, 0]))
            self.requested_counts[category] = count
            for _ in range(count):
                canvas = self._generate_single_pore_canvas(settings, settings.get("radius_mean", 10))
                mask = canvas == 0
                yy, xx = np.where(mask)
                if not len(yy):
                    raise RuntimeError("Empty generated pore")
                mask = mask[yy.min():yy.max()+1, xx.min():xx.max()+1]
                pores.append((category, mask))
        random.shuffle(pores)
        n_pairs = int(len(pores) * fraction / 2) if cfg.get("enabled", True) else 0
        if n_pairs and target <= 0:
            raise ValueError("Paired pores require target_area_percent > 0")
        groups = []
        for _ in range(n_pairs):
            first = pores.pop()
            different = [i for i, p in enumerate(pores) if p[0] != first[0]]
            second = pores.pop(random.choice(different) if different else -1)
            from .overlap import pair_masks
            for shape_attempt in range(50):
                a, b = first[1], second[1]
                try:
                    ma, mb = pair_masks(a, b, target, tolerance)
                    break
                except RuntimeError:
                    if shape_attempt == 49:
                        raise
                    refreshed = []
                    for category, _mask in (first, second):
                        settings = self._config["pore_settings"][category]
                        canvas = self._generate_single_pore_canvas(settings, settings.get("radius_mean",10))
                        mask = canvas == 0
                        yy, xx = np.where(mask)
                        if not len(yy):
                            raise RuntimeError("Empty regenerated pore")
                        refreshed.append((category,mask[yy.min():yy.max()+1,xx.min():xx.max()+1]))
                    first, second = refreshed
            groups.append([(first[0],ma),(second[0],mb)])
        groups += [[p] for p in pores]
        groups.sort(key=lambda g: np.logical_or.reduce([p[1] for p in g]).size, reverse=True)
        occupied = np.zeros((self._height,self._width),bool)
        self.instance_masks, self.instances, self.pairs = [], [], []
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*gap+1,2*gap+1))
        for group in groups:
            union = np.logical_or.reduce([p[1] for p in group])
            h,w = union.shape
            if h > self._height or w > self._width:
                raise RuntimeError("Pore group is larger than the image")
            forbidden = cv2.dilate(occupied.astype(np.uint8),kernel)>0
            for attempt in range(int(cfg.get("placement_attempts",3000))):
                y, x = random.randint(0,self._height-h), random.randint(0,self._width-w)
                if not np.any(forbidden[y:y+h,x:x+w] & union):
                    break
            else:
                raise RuntimeError("Cannot place all pore groups. Increase image size or reduce counts/radii.")
            ids = []
            for category, mask in group:
                full = np.zeros_like(occupied)
                full[y:y+h,x:x+w] = mask
                self.instance_masks.append(full)
                identity = len(self.instance_masks)
                ids.append(identity)
                self.instances.append({"id":identity,"category":category,"area_pixels":int(full.sum())})
            occupied[y:y+h,x:x+w] |= union
            if len(ids)==2:
                m1,m2 = self.instance_masks[-2:]
                area = int(np.count_nonzero(m1&m2))
                self.pairs.append({"ids":ids,"intersection_pixels":area,
                    "actual_percent":100.0*area/min(int(m1.sum()),int(m2.sum()))})
        return np.where(occupied,0,255).astype(np.uint8)
