"""person 2: local tesseract ocr and validation."""
import re
import cv2
import pytesseract


def validate_cnp(cnp):
    # checksum validation only; it does not prove a person's identity
    if not re.fullmatch(r'[0-9]{13}', cnp or '') or cnp[0] == '0':
        return False
    weights = '279146358279'
    remainder = sum(int(a)*int(b) for a,b in zip(cnp[:12], weights)) % 11
    return int(cnp[-1]) == (1 if remainder == 10 else remainder)


def mrz_checksum(text):
    values = '0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    return sum((0 if c == '<' else values.index(c)) * (7,3,1)[i%3]
               for i,c in enumerate(text)) % 10


def parse_mrz(text):
    # old romanian ID only: name line, followed by document-number line
    lines = [re.sub(r'\s+', '', line.upper()) for line in text.splitlines() if line.strip()]
    result = {'nume':'', 'prenume':'', 'serie':'', 'numar':'',
              'mrz_format_valid':False, 'mrz_document_valid':False}
    for i, first in enumerate(lines[:-1]):
        second = lines[i+1]
        if not first.startswith('IDROU'):
            continue
        if len(first) != 36 or len(second) != 36:
            continue
        if not re.fullmatch(r'[A-Z0-9<]{36}', second) or second[10:13] != 'ROU':
            continue
        match = re.fullmatch(r'([A-Z]+(?:<[A-Z]+)*)<<([A-Z]+(?:<[A-Z]+)*)<*', first[5:])
        if match:
            result['nume'], result['prenume'] = (v.replace('<',' ') for v in match.groups())
        doc = second[:9]
        if not re.fullmatch(r'[A-Z]{2}[0-9]{6}<', doc) or not second[9].isdigit():
            continue
        result['mrz_format_valid'] = bool(match)
        result['mrz_document_valid'] = mrz_checksum(doc) == int(second[9])
        if result['mrz_document_valid']:
            result['serie'], result['numar'] = doc[:2], doc[2:8]
        break
    return result


def read_text(image, lang='ron+eng', psm=7, whitelist=None):
    # upscale the roi and add a white border for tesseract
    if image.size == 0:
        return ''
    image = cv2.resize(image, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    image = cv2.copyMakeBorder(image, 10,10,10,10, cv2.BORDER_CONSTANT, value=255)
    config = f'--oem 3 --psm {psm}'
    if whitelist:
        config += f' -c tessedit_char_whitelist={whitelist}'
    return pytesseract.image_to_string(image, lang=lang, config=config).strip()


def clean_field(text, labels):
    lines = []
    for line in text.splitlines():
        if any(label.lower() in line.lower() for label in labels):
            # raw OCR remains available for review if a label shares a line with data
            continue
        if line.strip():
            lines.append(line.strip())
    return ' '.join(lines)


def extract_data(rois):
    raw = {}
    warnings = []
    # compare thresholded and normalized inputs when reading numeric fields
    raw['cnp'] = [read_text(rois['cnp'][v], 'eng', 7, '0123456789') for v in ('binary','gray')]
    candidates = []
    for text in raw['cnp']:
        candidates += re.findall(r'(?<![0-9])[0-9]{13}(?![0-9])', re.sub(r'\s+', '', text))
    valid = list(dict.fromkeys(c for c in candidates if validate_cnp(c)))
    cnp = valid[0] if len(valid)==1 else (candidates[0] if candidates and not valid else '')
    if len(valid)>1:
        warnings.append('Conflicting checksum-valid CNP readings; enter manually.')
    if not validate_cnp(cnp):
        warnings.append('CNP is missing or failed checksum validation.')
    raw['mrz'] = [read_text(rois['mrz'][v], 'eng', 6, 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<')
                  for v in ('binary','gray')]
    parses = [parse_mrz(t) for t in raw['mrz']]
    mrz = max(parses, key=lambda x: (x['mrz_document_valid'], x['mrz_format_valid'], bool(x['nume'])))
    if not mrz['mrz_document_valid'] or not mrz['mrz_format_valid']:
        warnings.append('MRZ incomplete or invalid; verify manually.')
    for field in ('nume','prenume','adresa'):
        raw[field] = read_text(rois[field]['binary'], 'ron+eng', 6)
    nume = clean_field(raw['nume'], ('nume','surname','nom'))
    prenume = clean_field(raw['prenume'], ('prenume','given name','prénom'))
    adresa = clean_field(raw['adresa'], ('domiciliu','address','adresse'))
    data = {'cnp':cnp, 'nume':mrz['nume'] or nume, 'prenume':mrz['prenume'] or prenume,
            'serie':mrz['serie'], 'numar':mrz['numar'], 'adresa':adresa}
    if mrz['nume'] or mrz['prenume']:
        warnings.append('Review name spelling and Romanian diacritics against the visual text.')
    return {'data':data, 'cnp_valid':validate_cnp(cnp), 'mrz':mrz,
            'raw_text':raw, 'warnings':warnings}
