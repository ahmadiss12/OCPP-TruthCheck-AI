"""Small read-only adapter for the E80 Excel layout. Never executes formulas."""
from io import BytesIO
import re
from xml.etree import ElementTree as ET
from zipfile import ZipFile

NS = '{http://schemas.openxmlformats.org/spreadsheetml/2006/main}'
LIMIT = 12 * 1024 * 1024


def xml_part(archive, name):
    if archive.getinfo(name).file_size > 40 * 1024 * 1024:
        raise ValueError('Worksheet is too large for the local demo.')
    raw = archive.read(name)
    if b'<!DOCTYPE' in raw.upper() or b'<!ENTITY' in raw.upper():
        raise ValueError('Unsupported workbook XML.')
    return ET.fromstring(raw)


class LogWorkbook:
    """Read strings only. Use the timestamp embedded in Trs Log, not the date column."""
    @staticmethod
    def rows(data, number=1):
        if not 0 < len(data) <= LIMIT:
            raise ValueError('Choose an Excel log under 12 MB.')
        with ZipFile(BytesIO(data)) as archive:
            strings = []
            if 'xl/sharedStrings.xml' in archive.namelist():
                pool = xml_part(archive, 'xl/sharedStrings.xml')
                strings = [''.join(x.itertext()) for x in pool.findall(NS+'si')]
            path = f'xl/worksheets/sheet{number}.xml'
            if path not in archive.namelist():
                return
            sheet = xml_part(archive, path)
        # The second E80 export sheet has no column headings.
        headers = {} if number == 1 else {'DeviceID':'A','SessionID':'C','Trs Log':'E'}
        for row in sheet.find(NS+'sheetData').findall(NS+'row'):
            fields = {}
            for cell in row.findall(NS+'c'):
                col = re.match('[A-Z]+', cell.get('r'))[0]
                kind = cell.get('t')
                val = cell.findtext(NS+'v', '')
                if kind == 's':
                    val = strings[int(val)]
                elif kind == 'inlineStr':
                    val = ''.join(cell.find(NS+'is').itertext())
                fields[col] = val.strip()
            if not headers:
                headers = {v: k for k, v in fields.items()}
                if not {'DeviceID', 'SessionID', 'Trs Log'}.issubset(headers):
                    raise ValueError('Expected DeviceID, SessionID and Trs Log in the first row.')
                continue
            if fields.get(headers['Trs Log']) and fields[headers['Trs Log']] != 'Trs Log':
                yield (int(row.get('r')), fields[headers['DeviceID']],
                       fields.get(headers['SessionID'], ''), fields[headers['Trs Log']])
