"""Shared augmentation settings for dataset exports."""

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QCheckBox, QDoubleSpinBox, QGridLayout, QHBoxLayout, QSpinBox, QVBoxLayout, QWidget

from .dataset_splits import DATASET_SPLITS
from .qt_widgets import card, label
from .training_transforms import APPEARANCE_SETTINGS, OPERATIONS, TRANSPOSES, Augmentation


def number_field(layout, title, column, minimum, maximum, default):
    widget = QSpinBox()
    widget.setAccessibleName(title)
    widget.setRange(minimum, maximum)
    widget.setValue(default)
    caption = label(title)
    caption.setBuddy(widget)
    layout.addWidget(caption, 0, column)
    layout.addWidget(widget, 1, column)
    layout.setColumnStretch(column, 1)
    return widget


class AugmentationOptions(QWidget):
    changed = Signal()

    def __init__(self, augmentation=Augmentation(), splits=("train",), *, all_samples=False, compact=False):
        super().__init__()
        self.validation_only = False
        self.all_samples = all_samples
        self.unpartitioned = False
        initial = augmentation or Augmentation()
        values = dict(initial.operations)
        if compact:
            self.setObjectName("compactAugmentation")
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(8 if compact else 10)

        scope, scope_layout = card()
        scope_inset = 6 if compact else 10
        scope_layout.setContentsMargins(14, scope_inset, 14, scope_inset)
        scope_row = QHBoxLayout()
        self.enabled_checkbox = QCheckBox("生成增强图")
        self.enabled_checkbox.setChecked(augmentation is not None)
        scope_row.addWidget(self.enabled_checkbox)
        self.scope_selector = QWidget()
        split_row = QHBoxLayout(self.scope_selector)
        split_row.setContentsMargins(0, 0, 0, 0)
        split_row.setSpacing(17)
        split_row.addWidget(label("增强范围", "fieldLabel"))
        self.splits = {}
        for split in DATASET_SPLITS:
            widget = QCheckBox(split)
            widget.setChecked(split in splits)
            widget.toggled.connect(self.changed)
            self.splits[split] = widget
            split_row.addWidget(widget)
        scope_row.addWidget(self.scope_selector)
        self.fixed_scope = label("增强范围　全部原图" if all_samples else "增强范围　val（验证集）", "fieldLabel")
        scope_row.addWidget(self.fixed_scope)
        scope_row.addStretch()
        scope_layout.addLayout(scope_row)
        layout.addWidget(scope)

        self.operations_panel = QWidget()
        operations = QHBoxLayout(self.operations_panel)
        operations.setContentsMargins(0, 0, 0, 0)
        operations.setSpacing(10)
        geometry, geometry_layout = card()
        appearance, appearance_layout = card()
        for section in (geometry_layout, appearance_layout):
            section.setContentsMargins(14, 8 if compact else 11, 14, 8 if compact else 12)
            section.setSpacing(6 if compact else 8)
        geometry_layout.addWidget(label("几何变换", "fieldLabel"))
        appearance_layout.addWidget(label("画面调整", "fieldLabel"))
        operations.addWidget(geometry, 1)
        operations.addWidget(appearance, 1)
        layout.addWidget(self.operations_panel)

        transforms = QGridLayout()
        transforms.setVerticalSpacing(7)
        geometry_layout.addLayout(transforms)
        self.operations = {}
        for index, name in enumerate(TRANSPOSES):
            control = QCheckBox(OPERATIONS[name])
            control.setChecked(name in values)
            control.toggled.connect(self.changed)
            transforms.addWidget(control, index // 2, index % 2)
            self.operations[name] = (control, None)
        geometry_layout.addStretch()
        geometry_layout.addWidget(label("生成参数", "fieldLabel"))
        fields = QGridLayout()
        fields.setHorizontalSpacing(10)
        geometry_layout.addLayout(fields)
        self.outputs = number_field(fields, "每张新增", 0, 1, 100, initial.outputs_per_image)
        self.combination = number_field(fields, "最多组合", 1, 1, len(OPERATIONS), initial.max_operations)
        self.combination.setToolTip("每张增强图最多组合的操作数")
        self.seed = number_field(fields, "增强种子" if all_samples else "随机种子", 2, 0, 2_147_483_647, initial.seed)
        for field in (self.outputs, self.combination, self.seed):
            field.valueChanged.connect(self.changed)

        effects = QGridLayout()
        effects.setHorizontalSpacing(10)
        effects.setVerticalSpacing(4 if compact else 5)
        effects.setColumnStretch(0, 1)
        appearance_layout.addLayout(effects)
        for row, (name, (default, minimum, maximum)) in enumerate(APPEARANCE_SETTINGS.items()):
            title = OPERATIONS[name]
            control = QCheckBox(title)
            control.setChecked(name in values)
            value = QDoubleSpinBox()
            value.setAccessibleName(title)
            value.setRange(minimum, maximum)
            value.setValue(values.get(name, default))
            value.setSingleStep(0.1)
            value.setEnabled(control.isChecked())
            value.setFixedWidth(94)
            control.toggled.connect(value.setEnabled)
            control.toggled.connect(self.changed)
            value.valueChanged.connect(self.changed)
            effects.addWidget(control, row, 0)
            effects.addWidget(value, row, 1)
            self.operations[name] = (control, value)

        self.enabled_checkbox.toggled.connect(self.refresh_enabled)
        self.set_validation_only(False)

    def augmentation_enabled(self):
        return self.all_samples or self.validation_only or self.enabled_checkbox.isChecked()

    def set_validation_only(self, fixed):
        self.validation_only = fixed
        self.update_scope()

    def set_unpartitioned(self, enabled):
        self.unpartitioned = enabled
        self.update_scope()

    def update_scope(self):
        forced = self.validation_only or self.all_samples
        fixed_scope = forced or self.unpartitioned
        self.fixed_scope.setText("增强范围　val（验证集）" if self.validation_only else "增强范围　全部原图")
        self.enabled_checkbox.setVisible(not forced)
        self.scope_selector.setVisible(not fixed_scope)
        self.fixed_scope.setVisible(fixed_scope)
        self.refresh_enabled()

    def refresh_enabled(self):
        enabled = self.augmentation_enabled()
        self.scope_selector.setEnabled(enabled)
        self.operations_panel.setEnabled(enabled)
        self.changed.emit()

    def settings(self):
        if not self.augmentation_enabled():
            return None, ()
        if self.all_samples or self.unpartitioned:
            splits = DATASET_SPLITS
        elif self.validation_only:
            splits = ("val",)
        else:
            splits = tuple(split for split, field in self.splits.items() if field.isChecked())
        operations = tuple((name, value.value() if value is not None else None)
                           for name, (field, value) in self.operations.items() if field.isChecked())
        if not operations and (self.all_samples or self.validation_only):
            raise ValueError("请选择至少一种增强操作。")
        if not splits or not operations:
            raise ValueError("请选择增强集合和操作，或关闭增强。")
        return Augmentation(operations, self.outputs.value(), self.combination.value(), self.seed.value()), splits
