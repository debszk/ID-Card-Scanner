import re
from datetime import datetime
from statistics import median

from roi_extractor import (
    detect_text_regions,
    group_text_lines,
    normalize_word,
    crop_words,
    visualize_text_regions
)

FIELDS = [
    'last_name', 'first_name', 'cnp',
    'series', 'number', 'address',
    'issued_by', 'issue_date', 'expiry_date'
]

LABELS = {
    'last_name': r'\b(?:nume|nom|last\s+name)\b',
    'first_name': r'\b(?:prenume|prenom|first\s+name)\b',
    'nationality': r'\b(?:cetatenie|nationalite|nationality)\b',
    'birthplace': r'\b(?:locul\s+nasterii|lieu\s+de\s+naissance|place\s+of\s+birth)\b',
    'address': r'\b(?:domiciliu|adresse|address)\b',
    'issued_by': r'\b(?:emisa(?:\s+de)?|delivree|issued\s+by)\b',
    'validity': r'\b(?:valabilitate|validite|validity)\b',
    'sex': r'\b(?:sex|sexe)\b'
}

DATE = r'\d{2}[./]\d{2}[./](?:\d{4}|\d{2})'


def validate_cnp(cnp):

    # verify the control digit
    if not re.fullmatch(r'[0-9]{13}', cnp or '') or cnp[0] == '0':
        return False

    check = sum(
        int(a) * int(b)
        for a, b in zip(cnp, '279146358279')
    ) % 11

    return int(cnp[-1]) == (1 if check == 10 else check)


def normalize_date(text):

    text = text.replace('/', '.')

    for fmt in ('%d.%m.%Y', '%d.%m.%y'):

        try:
            return datetime.strptime(
                text, fmt
            ).strftime('%d.%m.%Y')

        except ValueError:
            pass

    return ''


def mrz_checksum(text):

    weights = (7, 3, 1)

    return sum(
        (
            int(c) if c.isdigit()
            else ord(c) - 55 if 'A' <= c <= 'Z'
            else 0
        ) * weights[i % 3]

        for i, c in enumerate(text)

    ) % 10


def parse_mrz(text):

    # parse the classic romanian id layout
    lines = [
        re.sub(r'[^A-Z0-9<]', '', line.upper())
        for line in text.splitlines()
    ]

    result = {}

    for line in lines:

        if line.startswith('IDROU') and '<<' in line[5:]:

            last, first = line[5:].split('<<', 1)

            if (
                re.fullmatch(r'[A-Z<]+', last)
                and re.fullmatch(r'[A-Z<]+', first)
                and first.strip('<')
            ):

                result['last_name'] = last.replace('<', ' ').strip()
                result['first_name'] = first.replace('<', ' ').strip()

        match = re.match(
            r'^([A-Z]{2})(\d{6})[<0-9]*ROU\d{6}[MF<](\d{6})(\d)',
            line
        )

        if match:

            result['series'], result['number'] = match.group(1, 2)

            raw, digit = match.group(3, 4)

            result['expiry_valid'] = (
                mrz_checksum(raw) == int(digit)
            )

            try:

                result['expiry_date'] = datetime.strptime(
                    raw, '%y%m%d'
                ).strftime('%d.%m.%Y')

            except ValueError:

                result['expiry_valid'] = False

    return result


def span_words(line, start, end):

    words = []
    position = 0

    for word in line['words']:

        stop = position + len(word['text'])

        if position < end and stop > start:
            words.append(word)

        position = stop + 1

    return words


def locate_fields(lines):

    # identify fields using text and relative positions
    values = dict.fromkeys(FIELDS, '')
    boxes = {}
    labels = {}
    mrz_lines = []

    if not lines:
        return values, boxes

    typical = median(l['height'] for l in lines)

    for i, line in enumerate(lines):

        normalized = normalize_word(line['text'])
        compact = re.sub(r'\s+', '', line['text'].upper())

        # locate the mrz lines
        if (
            re.search(r'IDROU[A-Z<]', compact)
            or re.search(r'[A-Z]{2}\d{6}[<0-9]*ROU\d', compact)
        ):

            mrz_lines.append(line)
            continue

        # locate the field labels
        for key, pattern in LABELS.items():

            match = re.search(pattern, normalized)

            if match and key not in labels:

                words = span_words(
                    line, match.start(), match.end()
                )

                if words:
                    labels[key] = (
                        i,
                        min(w['x'] for w in words)
                    )

        # locate the cnp
        for m in re.finditer(
            r'(?<!\d)\d{13}(?!\d)',
            line['text']
        ):

            if not values['cnp'] or validate_cnp(m.group()):

                values['cnp'] = m.group()
                boxes['cnp'] = span_words(line, *m.span())

        # locate the series and number
        m = re.search(
            r'\b([A-Z]{2})\s*(?:NR\.?\s*)?(\d{6})\b',
            line['text'].upper()
        )

        if m and not values['number']:

            values['series'], values['number'] = m.group(1, 2)
            boxes['series_number'] = span_words(line, *m.span())

        # locate the validity dates
        m = re.search(
            rf'({DATE})\s*[-–—]\s*({DATE})',
            line['text']
        )

        if m and not values['issue_date']:

            values['issue_date'], values['expiry_date'] = (
                normalize_date(m.group(j))
                for j in (1, 2)
            )

            issue_words = span_words(line, *m.span(1))
            expiry_words = span_words(line, *m.span(2))

            if any(w in expiry_words for w in issue_words):

                # both dates may belong to the same bounding box
                boxes['validity_dates'] = span_words(
                    line, *m.span()
                )

            else:

                boxes['issue_date'] = issue_words
                boxes['expiry_date'] = expiry_words

    def collect_below(key, stop_keys, multiline=False):

        if key not in labels:
            return

        index, x = labels[key]
        anchor = lines[index]

        # find the next label in the same column
        stops = [
            j for k, (j, lx) in labels.items()
            if k in stop_keys
            and j > index
            and abs(lx - x) <= 4 * typical
        ]

        stop = min(stops, default=len(lines))

        selected = []
        pieces = []

        for line in lines[index + 1:stop]:

            if line['center'] - anchor['center'] > typical * (
                7 if multiline else 3.2
            ):
                break

            if line in mrz_lines:
                break

            words = [
                w for w in line['words']
                if w['x'] >= x - 1.5 * typical
            ]

            if not words or words[0]['x'] > x + 3 * typical:
                continue

            run = []

            for word in words:

                if (
                    re.search(DATE, word['text'])
                    or re.search(
                        LABELS['validity'],
                        word['normalized_text']
                    )
                ):
                    break

                if run and word['x'] - (
                    run[-1]['x'] + run[-1]['width']
                ) > 4 * typical:
                    break

                run.append(word)

            text = ' '.join(
                w['text'] for w in run
            ).strip()

            if not text or any(
                re.search(p, normalize_word(text))
                for p in LABELS.values()
            ):
                continue

            if key in ('last_name', 'first_name') and (
                not re.fullmatch(r"[\w\s'’\-]+", text)
                or any(c.isdigit() for c in text)
            ):
                continue

            selected.extend(run)
            pieces.append(text)

            if not multiline:
                break

        if selected:

            values[key] = ' '.join(pieces)
            boxes[key] = selected

    collect_below(
        'last_name',
        {'first_name', 'nationality', 'birthplace', 'address'}
    )

    collect_below(
        'first_name',
        {'nationality', 'birthplace', 'address', 'issued_by'}
    )

    collect_below(
        'address',
        {'issued_by'},
        True
    )

    collect_below(
        'issued_by',
        {'validity'}
    )

    if mrz_lines:

        boxes['mrz'] = [
            w for line in mrz_lines
            for w in line['words']
        ]

    return values, boxes


def process_ocr(image):

    regions = detect_text_regions(image)
    lines = group_text_lines(regions)

    data, boxes = locate_fields(lines)

    # try otsu for missing fields
    if any(not v for v in data.values()):

        alternative = detect_text_regions(
            image, method='otsu'
        )

        other_data, other_boxes = locate_fields(
            group_text_lines(alternative)
        )

        for key in FIELDS:

            if not data[key] and other_data[key]:

                data[key] = other_data[key]

                box_key = (
                    'series_number'
                    if key in ('series', 'number')
                    else key
                )

                if box_key in other_boxes:

                    boxes[box_key] = other_boxes[box_key]

                elif (
                    key in ('issue_date', 'expiry_date')
                    and 'validity_dates' in other_boxes
                ):

                    boxes['validity_dates'] = other_boxes['validity_dates']

        if 'mrz' not in boxes and 'mrz' in other_boxes:
            boxes['mrz'] = other_boxes['mrz']

    mrz_lines = [
        l['text'] for l in lines
        if re.search(
            r'IDROU|[A-Z]{2}\d{6}[<0-9]*ROU',
            l['text'].replace(' ', '').upper()
        )
    ]

    mrz = parse_mrz('\n'.join(mrz_lines))

    # read the mrz again using its own character set
    if 'mrz' in boxes:

        import cv2
        import pytesseract

        crop = crop_words(
            image,
            boxes['mrz'],
            padding=6
        )

        if crop is not None:

            gray = cv2.cvtColor(
                crop,
                cv2.COLOR_BGR2GRAY
            )

            gray = cv2.resize(
                gray, None,
                fx=2, fy=2,
                interpolation=cv2.INTER_CUBIC
            )

            raw = pytesseract.image_to_string(
                gray,
                lang='eng',
                config='--psm 6 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789<'
            )

            second = parse_mrz(raw)

            for key, value in second.items():

                if key not in mrz:
                    mrz[key] = value

            if second.get('expiry_valid') and not mrz.get('expiry_valid'):

                mrz['expiry_date'] = second['expiry_date']
                mrz['expiry_valid'] = True

    warnings = []

    if not validate_cnp(data['cnp']):
        warnings.append('CNP absent or invalid control digit.')

    for key in FIELDS:

        if not data[key]:
            warnings.append(f'Missing field: {key}.')

    if not mrz:
        warnings.append('MRZ could not be parsed.')

    elif not mrz.get('expiry_valid', False):
        warnings.append('MRZ expiry could not be verified.')

    # compare the printed information with the mrz
    for key in (
        'last_name', 'first_name',
        'series', 'number', 'expiry_date'
    ):

        if data[key] and mrz.get(key):

            a = re.sub(
                r'[^a-z0-9]', '',
                normalize_word(data[key])
            )

            b = re.sub(
                r'[^a-z0-9]', '',
                normalize_word(mrz[key])
            )

            if a != b:
                warnings.append(
                    f'MRZ mismatch: {key}. Review manually.'
                )

    if data['issue_date'] and data['expiry_date']:

        if datetime.strptime(
            data['issue_date'], '%d.%m.%Y'
        ) > datetime.strptime(
            data['expiry_date'], '%d.%m.%Y'
        ):

            warnings.append('Issue date is after expiry date.')

    return dict(
        data=data,
        cnp_valid=validate_cnp(data['cnp']),
        mrz_data=mrz,
        mrz_expiry_valid=mrz.get('expiry_valid', False),
        warnings=warnings,
        rois={
            k: crop_words(image, w)
            for k, w in boxes.items()
        },
        text_detection=visualize_text_regions(image, regions)
    )