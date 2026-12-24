from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from dataset_manager.application.preprocessing.models import OperationType, ProcessingScope


class OutputMode(str, Enum):
    REQUIRED = "required"
    OPTIONAL_SOURCE = "optional_source"
    IN_PLACE = "in_place"


@dataclass(frozen=True, slots=True)
class OperationSpec:
    output_mode: OutputMode = OutputMode.REQUIRED
    allowed_scopes: frozenset[ProcessingScope] = frozenset(ProcessingScope)
    scope_error: str = "当前处理范围不适用于所选操作"

    @property
    def fixed_scope(self) -> ProcessingScope | None:
        if len(self.allowed_scopes) == 1:
            return next(iter(self.allowed_scopes))
        return None

    def validate_scope(self, scope: ProcessingScope) -> None:
        if scope not in self.allowed_scopes:
            raise ValueError(self.scope_error)


_VALID_ONLY = frozenset({ProcessingScope.VALID_ANNOTATIONS})
_ALL_ONLY = frozenset({ProcessingScope.ALL_IMAGES})
_WITHOUT_ONLY = frozenset({ProcessingScope.WITHOUT_JSON})

_SPECS = {
    OperationType.ANNOTATION_CROP: OperationSpec(
        OutputMode.OPTIONAL_SOURCE,
        _VALID_ONLY,
        "标签处理仅支持具有有效 LabelMe JSON 的图片",
    ),
    OperationType.LABEL_SPLIT: OperationSpec(
        allowed_scopes=_VALID_ONLY,
        scope_error="标签处理仅支持具有有效 LabelMe JSON 的图片",
    ),
    OperationType.LABEL_RENAME: OperationSpec(
        OutputMode.IN_PLACE,
        _VALID_ONLY,
        "标签处理仅支持具有有效 LabelMe JSON 的图片",
    ),
    OperationType.DATASET_SPLIT: OperationSpec(
        allowed_scopes=_ALL_ONLY,
        scope_error="数据集比例划分必须处理全部图片，包括无 JSON 图片",
    ),
    OperationType.DELETE_UNANNOTATED: OperationSpec(
        OutputMode.IN_PLACE,
        _WITHOUT_ONLY,
        "删除无 JSON 图片仅支持‘没有对应 JSON 的图片’范围",
    ),
    OperationType.DELETE_BLANK: OperationSpec(
        OutputMode.IN_PLACE,
        _ALL_ONLY,
        "空白图片删除仅支持‘处理全部图片’范围",
    ),
}


def operation_spec(operation: OperationType) -> OperationSpec:
    return _SPECS.get(operation, OperationSpec())
