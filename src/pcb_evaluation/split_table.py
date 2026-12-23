"""Model-backed tables for the image and sample lists on the split page."""

from PySide6.QtCore import QAbstractTableModel, QModelIndex, Qt
from PySide6.QtWidgets import QAbstractItemView, QHeaderView, QTableView


class SplitTableModel(QAbstractTableModel):
    def __init__(self, headers, search_columns, split_column, parent):
        super().__init__(parent)
        self.headers = headers
        self.search_columns = search_columns
        self.split_column = split_column
        self.rows = []
        self.visible = []
        self.query = ""
        self.split = None
        self.sort_column = -1
        self.sort_order = Qt.SortOrder.AscendingOrder

    def rowCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.visible)

    def columnCount(self, parent=QModelIndex()):
        return 0 if parent.isValid() else len(self.headers)

    def headerData(self, section, orientation, role=Qt.ItemDataRole.DisplayRole):
        if orientation == Qt.Orientation.Horizontal and role == Qt.ItemDataRole.DisplayRole and 0 <= section < len(self.headers):
            return self.headers[section]
        return super().headerData(section, orientation, role)

    def data(self, index, role=Qt.ItemDataRole.DisplayRole):
        if index.isValid() and role in (Qt.ItemDataRole.DisplayRole, Qt.ItemDataRole.ToolTipRole):
            return self.rows[self.visible[index.row()]][index.column()]

    def set_rows(self, rows):
        self.beginResetModel()
        self.rows = rows
        self.update_visible()
        self.endResetModel()

    def set_filter(self, query, split):
        query = query.strip().casefold()
        if (query, split) != (self.query, self.split):
            self.beginResetModel()
            self.query, self.split = query, split
            self.update_visible()
            self.endResetModel()

    def update_visible(self):
        self.visible = [row for row, values in enumerate(self.rows)
                        if (self.split is None or values[self.split_column] == self.split)
                        and (not self.query or any(self.query in values[col].casefold() for col in self.search_columns))]
        if self.sort_column >= 0:
            self.visible.sort(key=lambda row: self.rows[row][self.sort_column],
                              reverse=self.sort_order == Qt.SortOrder.DescendingOrder)

    def sort(self, column, order):
        self.layoutAboutToBeChanged.emit()
        indexes = self.persistentIndexList()
        original_rows = [self.visible[index.row()] for index in indexes]
        self.sort_column, self.sort_order = column, order
        self.update_visible()
        if indexes:
            positions = {row: index for index, row in enumerate(self.visible)}
            self.changePersistentIndexList(indexes, [self.index(positions[row], index.column())
                                                     for row, index in zip(original_rows, indexes)])
        self.layoutChanged.emit()


class SplitTableView(QTableView):
    def __init__(self, headers, search_columns, *, split_column=None):
        super().__init__()
        self.setModel(SplitTableModel(headers, search_columns, split_column, self))
        self.verticalHeader().hide()
        self.verticalHeader().setDefaultSectionSize(33)
        self.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        self.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.setAlternatingRowColors(True)
        self.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.setSortingEnabled(True)

    def set_rows(self, rows):
        self.model().set_rows(rows)

    def set_filter(self, query, split=None):
        self.model().set_filter(query, split)
