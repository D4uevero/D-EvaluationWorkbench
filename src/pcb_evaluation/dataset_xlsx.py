"""Write the training-count workbook using only the desktop app's existing runtime."""

from itertools import chain
from operator import itemgetter
from pathlib import Path
import re
from string import ascii_uppercase
from tempfile import NamedTemporaryFile
from xml.sax.saxutils import escape
from zipfile import ZIP_DEFLATED, ZipFile


SHEET_NS = "http://schemas.openxmlformats.org/spreadsheetml/2006/main"
REL_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
PACKAGE_NS = "http://schemas.openxmlformats.org/package/2006"
CONTENT_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml"
TEXT_ESCAPE = re.compile(r"_[xX][0-9a-fA-F]{4}_|[\x00-\x08\x0b-\x0d\x0e-\x1f\ud800-\udfff\ufffe\uffff]")

STYLES = f'''<styleSheet xmlns="{SHEET_NS}">
  <fonts count="2">
    <font><sz val="10"/><color rgb="FF233B50"/><name val="Microsoft YaHei"/></font>
    <font><b/><sz val="10"/><color rgb="FF233B50"/><name val="Microsoft YaHei"/></font>
  </fonts>
  <fills count="3">
    <fill><patternFill patternType="none"/></fill>
    <fill><patternFill patternType="gray125"/></fill>
    <fill><patternFill patternType="solid"><fgColor rgb="FFF2F2F2"/><bgColor indexed="64"/></patternFill></fill>
  </fills>
  <borders count="1"><border><left/><right/><top/><bottom/><diagonal/></border></borders>
  <cellStyleXfs count="1"><xf numFmtId="0" fontId="0" fillId="0" borderId="0"/></cellStyleXfs>
  <cellXfs count="3">
    <xf numFmtId="0" fontId="0" fillId="0" borderId="0" xfId="0" applyAlignment="1">
      <alignment vertical="center"/>
    </xf>
    <xf numFmtId="0" fontId="1" fillId="2" borderId="0" xfId="0" applyFont="1" applyFill="1" applyAlignment="1">
      <alignment horizontal="center" vertical="center"/>
    </xf>
    <xf numFmtId="3" fontId="0" fillId="0" borderId="0" xfId="0" applyNumberFormat="1" applyAlignment="1">
      <alignment horizontal="right" vertical="center"/>
    </xf>
  </cellXfs>
  <cellStyles count="1"><cellStyle name="Normal" xfId="0" builtinId="0"/></cellStyles>
</styleSheet>'''


def _cell(address, value, header):
    if isinstance(value, int):
        return f'<c r="{address}" s="2" t="n"><v>{value}</v></c>'
    if value is None:
        return ""
    text = TEXT_ESCAPE.sub(lambda match: f"_x{ord(match[0][0]):04X}_{match[0][1:]}", value)
    style = 1 if header else 0
    return f'<c r="{address}" s="{style}" t="inlineStr"><is><t xml:space="preserve">{escape(text)}</t></is></c>'


def _sheet_xml(columns, records):
    if len(records) >= 1_048_576:
        raise ValueError("统计结果超过 Excel 工作表的行数上限。")
    letters = ascii_uppercase[:len(columns)]
    headers = tuple(heading for _, heading, _ in columns)
    fields = itemgetter(*(key for key, _, _ in columns))
    column_xml = "".join(
        f'<col min="{index}" max="{index}" width="{width}" customWidth="1"/>'
        for index, (_, _, width) in enumerate(columns, start=1)
    )
    rows = []
    for number, values in enumerate(chain((headers,), map(fields, records)), start=1):
        cells = "".join(_cell(f"{letter}{number}", value, number == 1) for letter, value in zip(letters, values))
        rows.append(f'<row r="{number}">{cells}</row>')
    used_range = f"A1:{letters[-1]}{len(rows)}"
    return f'''<worksheet xmlns="{SHEET_NS}">
  <dimension ref="{used_range}"/>
  <sheetViews><sheetView showGridLines="0" workbookViewId="0">
    <pane ySplit="1" topLeftCell="A2" activePane="bottomLeft" state="frozen"/>
    <selection pane="bottomLeft" activeCell="A2" sqref="A2"/>
  </sheetView></sheetViews>
  <sheetFormatPr defaultRowHeight="14"/>
  <cols>{column_xml}</cols>
  <sheetData>{''.join(rows)}</sheetData>
  <autoFilter ref="{used_range}"/>
</worksheet>'''


def _relationships(entries):
    links = "".join(
        f'<Relationship Id="{key}" Type="{REL_NS}/{kind}" Target="{target}"/>'
        for key, kind, target in entries
    )
    return f'<Relationships xmlns="{PACKAGE_NS}/relationships">{links}</Relationships>'


def write_dataset_xlsx(path, report):
    """Export unfiltered count tables with numeric count columns."""
    path = Path(path)
    counts = (("boxes", "框数", 14), ("images", "覆盖图片数", 19))
    coarse_column = ("coarse", "粗类", 17)
    fine_column = ("fine", "小类", 26)
    sheets = (
        ("粗类汇总", (coarse_column, *counts), report["classes"]),
        ("小类明细", (coarse_column, fine_column, ("label", "完整标签", 38), *counts), report["labels"]),
        ("小类汇总", (fine_column, *counts), report["fine_classes"]),
    )
    entries = tuple(enumerate(sheets, start=1))
    workbook_sheets = "".join(f'<sheet name="{title}" sheetId="{i}" r:id="rId{i}"/>' for i, (title, _, _) in entries)
    sheet_parts = tuple((f"worksheets/sheet{i}.xml", "worksheet") for i, _ in entries)
    parts = (*sheet_parts, ("styles.xml", "styles"))
    overrides = "".join(
        f'<Override PartName="/xl/{part}" ContentType="{CONTENT_TYPE}.{kind}+xml"/>' for part, kind in parts
    )
    content_types = f'''<Types xmlns="{PACKAGE_NS}/content-types">
  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>
  <Default Extension="xml" ContentType="application/xml"/>
  <Override PartName="/xl/workbook.xml" ContentType="{CONTENT_TYPE}.sheet.main+xml"/>
  {overrides}
</Types>'''
    workbook = f'''<workbook xmlns="{SHEET_NS}" xmlns:r="{REL_NS}">
  <bookViews><workbookView activeTab="0"/></bookViews>
  <sheets>{workbook_sheets}</sheets>
  <calcPr calcMode="autoNoTable" iterate="1" iterateCount="100" iterateDelta="0.001"/>
</workbook>'''
    temporary = None
    try:
        with NamedTemporaryFile(dir=path.parent, suffix=".xlsx", delete=False) as handle:
            temporary = Path(handle.name)
            with ZipFile(handle, "w", ZIP_DEFLATED) as archive:
                archive.writestr("[Content_Types].xml", content_types)
                archive.writestr("_rels/.rels", _relationships((("rId1", "officeDocument", "xl/workbook.xml"),)))
                archive.writestr("xl/workbook.xml", workbook)
                archive.writestr("xl/_rels/workbook.xml.rels", _relationships(
                    (f"rId{i}", kind, part) for i, (part, kind) in enumerate(parts, start=1)
                ))
                archive.writestr("xl/styles.xml", STYLES)
                for i, (_, columns, records) in entries:
                    archive.writestr(f"xl/worksheets/sheet{i}.xml", _sheet_xml(columns, records))
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
