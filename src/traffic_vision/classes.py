"""Class mapping and color palette for traffic and safety detection."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import yaml

from traffic_vision.config import ClassesConfig, ConfigError

DEFAULT_BGR_COLORS: tuple[tuple[int, int, int], ...] = (
    (56, 204, 113),   # Emerald
    (235, 180, 52),   # Sky blue
    (246, 130, 59),   # Steel blue
    (180, 105, 255),  # Rose
    (0, 165, 255),    # Amber
    (212, 182, 6),    # Cyan
    (60, 220, 255),   # Yellow
    (68, 68, 239),    # Red
)


@dataclass(frozen=True)
class TrafficClass:
    canonical_id: int
    name: str
    source_id: int
    bgr_color: tuple[int, int, int]
    hex_color: str
    is_safety_critical: bool


def bgr_to_hex(bgr: tuple[int, int, int]) -> str:
    b, g, r = bgr
    return f"#{r:02X}{g:02X}{b:02X}"


class ClassMapping:
    """Canonical mapping between detector model IDs and traffic/safety classes."""

    def __init__(self, classes: list[TrafficClass]) -> None:
        if not classes:
            raise ConfigError("ClassMapping requires at least one class.")
        self._classes = sorted(classes, key=lambda c: c.canonical_id)
        self._by_canonical = {c.canonical_id: c for c in self._classes}
        self._by_source = {c.source_id: c for c in self._classes}
        self._by_name = {c.name.lower(): c for c in self._classes}

    @classmethod
    def from_config(cls, cfg: ClassesConfig) -> "ClassMapping":
        safety_set = {name.lower() for name in cfg.safety_critical_classes}
        items: list[TrafficClass] = []
        for idx, coco_id in enumerate(cfg.selected_coco_ids):
            name = cfg.coco_to_traffic_name[coco_id]
            raw_bgr = cfg.colors_bgr.get(name)
            if raw_bgr is not None:
                bgr = (int(raw_bgr[0]), int(raw_bgr[1]), int(raw_bgr[2]))
            else:
                bgr = DEFAULT_BGR_COLORS[idx % len(DEFAULT_BGR_COLORS)]
            items.append(
                TrafficClass(
                    canonical_id=idx,
                    name=name,
                    source_id=coco_id,
                    bgr_color=bgr,
                    hex_color=bgr_to_hex(bgr),
                    is_safety_critical=name.lower() in safety_set,
                )
            )
        return cls(items)

    @classmethod
    def from_dataset_yaml(
        cls,
        yaml_path: str | Path,
        safety_critical_classes: Iterable[str] | None = None,
    ) -> "ClassMapping":
        path = Path(yaml_path)
        if not path.exists():
            raise ConfigError(f"Dataset YAML not found: {path}")
        data = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        names = data.get("names")
        if isinstance(names, list):
            id_to_name = {i: str(n) for i, n in enumerate(names)}
        elif isinstance(names, dict):
            id_to_name = {int(k): str(v) for k, v in names.items()}
        else:
            raise ConfigError(f"Invalid 'names' definition in {path}")

        safety_set = {
            s.lower()
            for s in (
                safety_critical_classes
                if safety_critical_classes is not None
                else ["person", "bicycle", "motorcycle", "traffic light", "stop sign"]
            )
        }
        items: list[TrafficClass] = []
        for idx, (cid, name) in enumerate(sorted(id_to_name.items())):
            bgr = DEFAULT_BGR_COLORS[idx % len(DEFAULT_BGR_COLORS)]
            items.append(
                TrafficClass(
                    canonical_id=cid,
                    name=name,
                    source_id=cid,
                    bgr_color=bgr,
                    hex_color=bgr_to_hex(bgr),
                    is_safety_critical=name.lower() in safety_set,
                )
            )
        return cls(items)

    @property
    def classes(self) -> list[TrafficClass]:
        return list(self._classes)

    @property
    def names(self) -> list[str]:
        return [c.name for c in self._classes]

    @property
    def source_ids(self) -> list[int]:
        return [c.source_id for c in self._classes]

    def get_by_source_id(self, source_id: int) -> TrafficClass | None:
        return self._by_source.get(int(source_id))

    def get_by_canonical_id(self, canonical_id: int) -> TrafficClass | None:
        return self._by_canonical.get(int(canonical_id))

    def get_by_name(self, name: str) -> TrafficClass | None:
        return self._by_name.get(name.strip().lower())

    def filter_source_ids(self, selected_names: Iterable[str] | None) -> list[int]:
        if selected_names is None:
            return self.source_ids
        wanted = {n.strip().lower() for n in selected_names}
        return [c.source_id for c in self._classes if c.name.lower() in wanted]

    def to_summary_rows(self) -> list[dict[str, object]]:
        return [
            {
                "canonical_id": c.canonical_id,
                "source_model_id": c.source_id,
                "class_name": c.name,
                "safety_critical": c.is_safety_critical,
                "color_hex": c.hex_color,
            }
            for c in self._classes
        ]
