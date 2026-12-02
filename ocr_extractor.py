import re

from datetime import datetime
from collections import Counter
from statistics import median
import pytesseract
from tesseract_config import OCR_LANG


import cv2


from roi_extractor import (
    get_roi_variants,
    detect_text_regions,
    group_text_lines,
    normalize_word,
    crop_words,
    visualize_text_regions,
    extract_face
)


FIELDS = [
    'last_name',
    'first_name',
    'cnp',
    'series',
    'number',
    'address',
    'issued_by',
    'issue_date',
    'expiry_date'
]


LABELS = {
    'last_name': r'\b(?:nume|nom|last\s+name)\b',
    'first_name': r'\b(?:prenume|prenom|first\s+name)\b',
    'nationality': r'\b(?:cetatenie|nationalite|nationality)\b',
    'birthplace': r'\b(?:locul\s+nasterii|lieu\s+de\s+naissance|place\s+of\s+birth)\b',
    'address': r'\b(?:domiciliu|adresse|address)\b',
    'issued_by': r'\b(?:emisa|delivree|issued\s+by)\b',
    'validity': r'\b(?:valabilitate|validite|validity)\b',
    'sex': r'\b(?:sex|sexe)\b'
}


DATE = r'\d{2}[./]\d{2}[./](?:\d{4}|\d{2})(?!\d)'

SERIES_NUMBER = (
    r'\b([A-Z]{2})\s*(?:NR\.?\s*)?(\d{6})(?!\d)'
)


# validate the cnp control digit
def validate_cnp(cnp):

    if not re.fullmatch(
        r'[0-9]{13}',
        cnp or ''
    ):
        return False

    if cnp[0] == '0':
        return False

    control = '279146358279'

    total = sum(
        int(a) * int(b)
        for a, b in zip(cnp, control)
    )

    check = total % 11

    if check == 10:
        check = 1

    return int(cnp[-1]) == check


# normalize the date format
def normalize_date(text):

    text = text.replace('/', '.')

    for fmt in [
        '%d.%m.%Y',
        '%d.%m.%y'
    ]:

        try:

            return datetime.strptime(
                text,
                fmt
            ).strftime('%d.%m.%Y')

        except ValueError:
            pass

    return ''


# calculate the mrz control digit
def mrz_checksum(text):

    weights = [7, 3, 1]

    total = 0

    for i, char in enumerate(text):

        if char.isdigit():

            value = int(char)

        elif 'A' <= char <= 'Z':

            value = ord(char) - 55

        else:

            value = 0

        total += value * weights[i % 3]

    return total % 10


# parse the mrz of the classic romanian id
def parse_mrz(text):

    result = {}

    lines = [
        re.sub(
            r'[^A-Z0-9<]',
            '',
            line.upper()
        )
        for line in text.splitlines()
    ]

    for line in lines:

        # read the names from the first line
        if line.startswith('IDROU'):

            names = line[5:]

            if '<<' in names:

                last, first = names.split(
                    '<<',
                    1
                )

                last = last.replace(
                    '<',
                    ' '
                ).strip()

                first = first.replace(
                    '<',
                    ' '
                ).strip()

                if re.fullmatch(
                    r'[A-Z ]+',
                    last
                ):

                    result['last_name'] = last

                if re.fullmatch(
                    r'[A-Z ]+',
                    first
                ):

                    result['first_name'] = first

        # read the series and number
        document = re.match(
            r'^([A-Z]{2})(\d{6})[<0-9]*ROU',
            line
        )

        if document:

            result['series'] = (
                document.group(1)
            )

            result['number'] = (
                document.group(2)
            )

        # read the expiry date after the birth date
        if document:

            match = re.search(
                r'ROU\d{6}\d?[MF<](\d{6})(\d)',
                line
            )

            if match:

                raw_date = match.group(1)

                check_digit = int(
                    match.group(2)
                )

                try:

                    expiry = datetime.strptime(
                        raw_date,
                        '%y%m%d'
                    )

                    result['expiry_date'] = (
                        expiry.strftime('%d.%m.%Y')
                    )

                    result['expiry_valid'] = (
                        mrz_checksum(raw_date)
                        == check_digit
                    )

                except ValueError:

                    result['expiry_valid'] = False

    return result


# find the words belonging to a regex match
def span_words(line, start, end):

    words = []
    position = 0

    for word in line['words']:

        stop = position + len(
            word['text']
        )

        if position < end and stop > start:

            words.append(word)

        position = stop + 1

    return words


# dynamic field detection used as a fallback
def locate_fields(lines):

    values = dict.fromkeys(
        FIELDS,
        ''
    )

    boxes = {}
    labels = {}
    mrz_lines = []

    if not lines:
        return values, boxes

    typical = median(
        line['height']
        for line in lines
    )

    for i, line in enumerate(lines):

        text = line['text']

        normalized = normalize_word(text)

        compact = re.sub(
            r'\s+',
            '',
            text.upper()
        )

        # detect the mrz
        if (
            compact.startswith('IDROU')
            or re.search(
                r'[A-Z]{2}\d{6}[<0-9]*ROU',
                compact
            )
        ):

            mrz_lines.append(line)

            continue

        # locate the labels
        for key, pattern in LABELS.items():

            match = re.search(
                pattern,
                normalized
            )

            if match and key not in labels:

                words = span_words(
                    line,
                    *match.span()
                )

                if words:

                    labels[key] = (
                        i,
                        min(
                            w['x']
                            for w in words
                        )
                    )

        # detect the cnp
        for match in re.finditer(
            r'(?<!\d)\d{13}(?!\d)',
            text
        ):

            if (
                not values['cnp']
                or validate_cnp(match.group())
            ):

                values['cnp'] = match.group()

                boxes['cnp'] = span_words(
                    line,
                    *match.span()
                )

        # detect the series and number
        match = re.search(
            SERIES_NUMBER,
            text.upper()
        )

        if match and not values['number']:

            values['series'] = match.group(1)

            values['number'] = match.group(2)

            boxes['series_number'] = span_words(
                line,
                *match.span()
            )

        # detect the validity dates
        match = re.search(
            rf'({DATE})\s*[-–—]\s*({DATE})',
            text
        )

        if match and not values['issue_date']:

            values['issue_date'] = normalize_date(
                match.group(1)
            )

            values['expiry_date'] = normalize_date(
                match.group(2)
            )

            first = span_words(
                line,
                *match.span(1)
            )

            second = span_words(
                line,
                *match.span(2)
            )

            if any(w in second for w in first):

                boxes['validity_dates'] = (
                    span_words(
                        line,
                        *match.span()
                    )
                )

            else:

                boxes['issue_date'] = first
                boxes['expiry_date'] = second

    # collect text below a label
    def collect_below(
        key,
        stop_keys,
        multiline=False
    ):

        if key not in labels:
            return

        index, x = labels[key]

        anchor = lines[index]

        stops = [
            j for name, (j, lx) in labels.items()

            if name in stop_keys
            and j > index
            and abs(lx - x) <= 4 * typical
        ]

        stop = min(
            stops,
            default=len(lines)
        )

        selected = []
        pieces = []

        for line in lines[index + 1:stop]:

            distance = (
                line['center']
                - anchor['center']
            )

            if distance > typical * (
                9 if multiline else 4
            ):
                break

            if line in mrz_lines:
                break

            words = [
                w for w in line['words']
                if w['x'] >= x - 1.5 * typical
            ]

            if not words:
                continue

            if words[0]['x'] > x + 3 * typical:
                continue

            run = []

            for word in words:

                if (
                    re.search(
                        DATE,
                        word['text']
                    )
                    or re.search(
                        LABELS['validity'],
                        word['normalized_text']
                    )
                ):
                    break

                if run:

                    gap = word['x'] - (
                        run[-1]['x']
                        + run[-1]['width']
                    )

                    if gap > 4 * typical:
                        break

                run.append(word)

            text = ' '.join(
                w['text'] for w in run
            )

            if not text:
                continue

            if any(
                re.search(
                    pattern,
                    normalize_word(text)
                )
                for pattern in LABELS.values()
            ):

                continue

            if key in [
                'last_name',
                'first_name'
            ]:

                if not clean_name(text):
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
        {
            'first_name',
            'nationality',
            'birthplace',
            'address'
        }
    )

    collect_below(
        'first_name',
        {
            'nationality',
            'birthplace',
            'address',
            'issued_by'
        }
    )

    collect_below(
        'address',
        {'issued_by'},
        multiline=True
    )

    collect_below(
        'issued_by',
        {'validity'}
    )

    if mrz_lines:

        boxes['mrz'] = [
            word
            for line in mrz_lines
            for word in line['words']
        ]

    return values, boxes


# preprocess an individual roi
def preprocess_roi(image, method='gray'):

    if image is None or image.size == 0:
        return None

    if image.ndim == 3:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    else:

        gray = image.copy()

    # improve local contrast
    if method == 'clahe':

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        gray = clahe.apply(gray)

    # enlarge the characters
    gray = cv2.resize(
        gray,
        None,
        fx=3,
        fy=3,
        interpolation=cv2.INTER_CUBIC
    )

    # otsu thresholding
    if method == 'otsu':

        gray = cv2.GaussianBlur(
            gray,
            (3, 3),
            0
        )

        gray = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )[1]

    # adaptive thresholding
    elif method == 'adaptive':

        gray = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            51,
            7
        )

    # keep a light background
    if cv2.mean(gray)[0] < 100:

        gray = cv2.bitwise_not(gray)

    # add space around the text
    gray = cv2.copyMakeBorder(
        gray,
        20,
        20,
        20,
        20,
        cv2.BORDER_CONSTANT,
        value=255
    )

    return gray

# read text from an individual roi
def extract_text(
    image,
    psm=7,
    lang=OCR_LANG,
    whitelist=None,
    method='gray'
):

    processed = preprocess_roi(
        image,
        method
    )

    if processed is None:
        return ''

    config = f'--psm {psm}'

    if whitelist:

        config += (
            ' -c tessedit_char_whitelist='
            + whitelist
        )

    return pytesseract.image_to_string(
        processed,
        lang=lang,
        config=config
    ).strip()


# clean the extracted names
def clean_name(text):

    text = ' '.join(text.split())

    text = text.strip(
        '.,:;|/ '
    )

    if not text:
        return ''

    if not re.fullmatch(
        r"[^\W\d_]+(?:[ '’\-][^\W\d_]+)*",
        text
    ):

        return ''

    normalized = normalize_word(text)

    if any(
        re.search(pattern, normalized)
        for pattern in LABELS.values()
    ):

        return ''

    return text.upper()


# clean the address and issuing authority
def clean_text(text):

    lines = []

    for line in text.splitlines():

        line = line.strip()

        normalized = normalize_word(line)

        if not line:
            continue

        if any(
            re.search(pattern, normalized)
            for pattern in LABELS.values()
        ):

            continue

        lines.append(line)

    text = ' '.join(lines)

    return ' '.join(text.split())


# identify a valid cnp in the text
def clean_cnp(text):

    candidates = re.findall(
        r'(?<!\d)\d{13}(?!\d)',
        re.sub(r'\s+', '', text)
    )

    for candidate in candidates:

        if validate_cnp(candidate):

            return candidate

    return ''


# clean the document series
def clean_series(text):

    text = re.sub(
        r'[\s.]+',
        '',
        text.upper()
    )

    if re.fullmatch(
        r'[A-Z]{2}',
        text
    ):

        if text != 'NR':

            return text

    return ''


# clean the document number
def clean_number(text):

    text = re.sub(
        r'\s+',
        '',
        text
    )

    if re.fullmatch(
        r'\d{6}',
        text
    ):

        return text

    return ''


# clean a single date
def clean_date(text):

    matches = re.findall(
        DATE,
        text
    )

    if len(matches) != 1:
        return ''

    return normalize_date(
        matches[0]
    )


# extract the series and number together
def clean_series_number(text):

    match = re.search(
        SERIES_NUMBER,
        text.upper()
    )

    if match:

        if match.group(1) != 'NR':

            return (
                match.group(1),
                match.group(2)
            )

    return None


# extract both validity dates
def clean_validity(text):

    dates = re.findall(
        DATE,
        text
    )

    if len(dates) != 2:
        return None

    first = normalize_date(dates[0])

    second = normalize_date(dates[1])

    if not first or not second:
        return None

    issue = datetime.strptime(
        first,
        '%d.%m.%Y'
    )

    expiry = datetime.strptime(
        second,
        '%d.%m.%Y'
    )

    if issue > expiry:
        return None

    return first, second


# read a field using multiple image variants
def read_candidates(
    variants,
    key,
    cleaner,
    psm=7,
    whitelist=None,
    debug=None
):

    candidates = []

    methods = [
        ('normalized', 'gray'),
        ('color', 'otsu'),
        ('clean', 'gray')
    ]

    def read_variant(variant, method):

        roi = variants.get(variant, {}).get(key)

        if roi is None:
            return

        raw = extract_text(
            roi,
            psm=psm,
            whitelist=whitelist,
            method=method
        )

        value = cleaner(raw)

        # save the debugging results
        if debug is not None:

            debug.append({
                'Field': key,
                'Variant': variant,
                'Method': method,
                'Raw OCR': raw,
                'Cleaned OCR': str(value) if value else '',
                'Accepted': bool(value)
            })

        if value:
            candidates.append(value)

    for variant, method in methods:

        read_variant(variant, method)

    if len(candidates) < 2 or len(set(candidates)) > 1:

        extra_methods = [
            ('color', 'gray'),
            ('color', 'clahe'),
            ('color', 'adaptive'),
            ('binary', 'gray')
        ]

        for variant, method in extra_methods:

            read_variant(variant, method)

    return candidates

# select the most frequent reading
def select_candidate(candidates):

    if not candidates:
        return ''

    return Counter(candidates).most_common(1)[0][0]

# read both mrz lines using multiple methods
def extract_mrz(variants):

    best = {}
    raw_results = []

    for variant, method in [
        ('normalized', 'gray'),
        ('color', 'gray'),
        ('color', 'otsu'),
        ('clean', 'gray')
    ]:

        roi = variants.get(
            variant,
            {}
        ).get('mrz')

        if roi is None:
            continue

        raw = extract_text(
            roi,
            psm=6,
            lang=OCR_LANG,
            whitelist=(
                'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
                '0123456789<'
            ),
            method=method
        )

        if raw:

            raw_results.append(raw)

        parsed = parse_mrz(raw)

        # prefer a reading with a valid expiry
        score = len(parsed)

        if parsed.get('expiry_valid'):
            score += 10

        best_score = len(best)

        if best.get('expiry_valid'):
            best_score += 10

        if score > best_score:

            best = parsed

    return best, raw_results


# process the entire id card
def process_ocr(image, pipeline=None):

    data = dict.fromkeys(
        FIELDS,
        ''
    )

    warnings = []
    sources = {}
    candidates = {}
    debug = []

    # use the existing preprocessing results
    if pipeline is not None:

        variants = pipeline['rois']

    else:

        variants = get_roi_variants(
            image
        )

    rois = variants['color'].copy()

    # select the ocr settings for each field
    settings = {
        'last_name': (
            clean_name, 7, None
        ),

        'first_name': (
            clean_name, 7, None
        ),

        'cnp': (
            clean_cnp, 7,
            '0123456789'
        ),

        'series': (
            clean_series, 7,
            'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
        ),

        'number': (
            clean_number, 7,
            '0123456789'
        ),

        'address': (
            clean_text, 6, None
        ),

        'issued_by': (
            clean_text, 7, None
        ),

        'issue_date': (
            clean_date, 7,
            '0123456789./'
        ),

        'expiry_date': (
            clean_date, 7,
            '0123456789./'
        )
    }

    # read every field separately
    for key, (
        cleaner,
        psm,
        whitelist
    ) in settings.items():

        readings = read_candidates(
            variants,
            key,
            cleaner,
            psm,
            whitelist,
            debug=debug
        )

        candidates[key] = readings

        selected = select_candidate(
            readings
        )

        if selected:

            data[key] = selected

            sources[key] = 'individual roi'

        if len(set(readings)) > 1:

            warnings.append(
                f'OCR disagreement: {key}.'
            )

    # read the series and number together
    document_candidates = read_candidates(
        variants,
        'series_number',
        clean_series_number
    )

    document = select_candidate(
        document_candidates
    )

    if document:

        for key, value in zip(
            ['series', 'number'],
            document
        ):

            if not data[key]:

                data[key] = value

                sources[key] = 'combined document roi'

            elif data[key] != value:

                warnings.append(
                    f'Document number disagreement: {key}.'
                )

    # read both dates together for comparison
    validity_candidates = read_candidates(
        variants,
        'validity_dates',
        clean_validity
    )

    validity = select_candidate(
        validity_candidates
    )

    if validity:

        for key, value in zip(
            ['issue_date', 'expiry_date'],
            validity
        ):

            if (
                data[key]
                and data[key] != value
            ):

                warnings.append(
                    f'Validity date disagreement: {key}.'
                )

            # the full validity interval is less
            # likely to contain a truncated date
            data[key] = value

            sources[key] = 'combined validity roi'

    individual_ocr = data.copy()

    # detect text dynamically
    regions = detect_text_regions(
        image
    )

    lines = group_text_lines(
        regions
    )

    dynamic_data, dynamic_boxes = (
        locate_fields(lines)
    )

    # use dynamic detection for missing fields
    for key in FIELDS:

        if data[key]:
            continue

        value = dynamic_data.get(
            key,
            ''
        )

        if not value:
            continue

        cleaner = settings[key][0]

        value = cleaner(value)

        if not value:
            continue

        data[key] = value

        sources[key] = 'dynamic text detection'

        if key in dynamic_boxes:

            roi = crop_words(
                image,
                dynamic_boxes[key]
            )

            if roi is not None:

                rois[key] = roi

    # read and validate the mrz
    mrz, mrz_raw = extract_mrz(
        variants
    )

    # recover missing values from the mrz
    for key in [
        'last_name',
        'first_name',
        'series',
        'number',
        'expiry_date'
    ]:

        value = mrz.get(key)

        if not value:
            continue

        if key == 'expiry_date':

            if not mrz.get('expiry_valid'):
                continue

        if not data[key]:

            data[key] = value

            sources[key] = 'mrz'

            warnings.append(
                f'{key} recovered from MRZ. Verify manually.'
            )

        else:

            printed = re.sub(
                r'[^a-z0-9]',
                '',
                normalize_word(data[key])
            )

            machine = re.sub(
                r'[^a-z0-9]',
                '',
                normalize_word(value)
            )

            if printed != machine:

                warnings.append(
                    f'MRZ mismatch: {key}.'
                )

    # validate the cnp
    cnp_valid = validate_cnp(
        data['cnp']
    )

    if not cnp_valid:

        warnings.append(
            'CNP absent or invalid control digit.'
        )

    # check the validity dates
    if (
        data['issue_date']
        and data['expiry_date']
    ):

        issue = datetime.strptime(
            data['issue_date'],
            '%d.%m.%Y'
        )

        expiry = datetime.strptime(
            data['expiry_date'],
            '%d.%m.%Y'
        )

        if issue > expiry:

            warnings.append(
                'Issue date is after expiry date.'
            )

    # check the mrz validation
    mrz_valid = mrz.get(
        'expiry_valid',
        False
    )

    if not mrz_valid:

        warnings.append(
            'MRZ expiry could not be verified.'
        )

    # report missing information
    for key in FIELDS:

        if not data[key]:

            warnings.append(
                f'Missing field: {key}.'
            )

    # get the detected portrait
    if pipeline is not None:

        face = pipeline['face']

    else:

        face = extract_face(image)

    rois['face'] = face

    return {
        'data': data,
        'individual_ocr': individual_ocr,
        'dynamic_data': dynamic_data,
        'candidates': candidates,
        'debug': debug,
        'sources': sources,
        'cnp_valid': cnp_valid,
        'mrz_data': mrz,
        'mrz_raw': mrz_raw,
        'mrz_expiry_valid': mrz_valid,
        'warnings': warnings,
        'rois': rois,
        'face': face,
        'text_detection': visualize_text_regions(
            image,
            regions
        )
    }