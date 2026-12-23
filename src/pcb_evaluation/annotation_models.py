"""The read-only shape projection used by the LabelMe preview canvas."""

from dataclasses import dataclass

from .dataset_catalog import shape_points


@dataclass
class LabelMeShape:
    label: str
    points: list
    shape_type: str | None


@dataclass
class LabelMeDocument:
    shapes: list[LabelMeShape]

    @classmethod
    def from_shapes(cls, shapes):
        return cls([LabelMeShape(str(shape.get("label", "")), shape_points(shape), shape.get("shape_type"))
                    if isinstance(shape, dict) else LabelMeShape("", [], None) for shape in shapes])
