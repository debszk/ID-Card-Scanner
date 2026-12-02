import os
import re
from pathlib import Path

import pymupdf as fitz

from document_analyzer import detect_fields, SKIP
from doc_generator import prepare_data


def get_font():

    # find an installed unicode font
    candidates = [
        os.getenv('PDF_FONT'),
        r'C:\Windows\Fonts\times.ttf',
        '/usr/share/fonts/truetype/liberation2/LiberationSerif-Regular.ttf',
        '/usr/share/fonts/truetype/dejavu/DejaVuSerif.ttf'
    ]

    for candidate in candidates:

        if candidate and Path(candidate).is_file():
            return candidate

    raise ValueError(
        'Set PDF_FONT to an installed Unicode TTF font.'
    )


def fill_text(text, values):

    count = 0

    # replace the detected blanks
    for field in reversed(detect_fields(text)):

        key = field['field']

        if (
            key == 'address_continuation'
            and values.get('address')
        ):

            value = ''

        elif key not in SKIP and values.get(key):

            value = values[key]
            count += 1

        else:

            continue

        text = (
            text[:field['start']]
            + value
            + text[field['end']:]
        )

    text = re.sub(r'\s+', ' ', text).strip()

    return re.sub(
        r'\s+([,;.])',
        r'\1',
        text
    ), count


def fill_pdf_document(input_path, output_path, data):

    values = prepare_data(data)
    font = get_font()
    count = 0

    with fitz.open(input_path) as document:

        for page in document:

            changes = []

            # get all text blocks
            blocks = [
                b
                for b in page.get_text('dict')['blocks']
                if b['type'] == 0
            ]

            for block in blocks:

                spans = [
                    s
                    for line in block['lines']
                    for s in line['spans']
                ]

                text = ' '.join(
                    ''.join(
                        s['text'] for s in line['spans']
                    )
                    for line in block['lines']
                )

                if '_' not in text or not spans:
                    continue

                completed, n = fill_text(text, values)

                if not n:
                    continue

                # avoid replacing complex text blocks
                if any(
                    abs(s['size'] - spans[0]['size']) > .5
                    for s in spans
                ):

                    raise ValueError(
                        'Mixed font sizes in a fillable PDF '
                        'paragraph are not supported.'
                    )

                rect = fitz.Rect(block['bbox'])

                if any(
                    (rect & fitz.Rect(b['bbox'])).get_area() > 0.1
                    for b in blocks
                    if b is not block
                ):

                    raise ValueError(
                        'Overlapping PDF text blocks cannot '
                        'be safely filled.'
                    )

                size = spans[0]['size']
                color_int = spans[0]['color']

                color = tuple(
                    ((color_int >> shift) & 255) / 255
                    for shift in (16, 8, 0)
                )

                # check if the completed text fits
                with fitz.open() as test:

                    p = test.new_page(
                        width=page.rect.width,
                        height=page.rect.height
                    )

                    while size >= 8:

                        room = p.insert_textbox(
                            rect,
                            completed,
                            fontsize=size,
                            fontname='FormFont',
                            fontfile=font,
                            align=fitz.TEXT_ALIGN_JUSTIFY,
                            color=color
                        )

                        if room >= 0:
                            break

                        size -= .5

                    else:

                        raise ValueError(
                            'The completed text does not fit '
                            'the PDF paragraph.'
                        )

                changes.append(
                    (rect, completed, size, color)
                )

                count += n

            # remove the original text
            for rect, _, _, _ in changes:

                page.add_redact_annot(
                    rect,
                    fill=False,
                    cross_out=False
                )

            if changes:

                page.apply_redactions(
                    images=0,
                    graphics=0,
                    text=0
                )

            # insert the completed text
            for rect, completed, size, color in changes:

                result = page.insert_textbox(
                    rect,
                    completed,
                    fontsize=size,
                    fontname='FormFont',
                    fontfile=font,
                    align=fitz.TEXT_ALIGN_JUSTIFY,
                    color=color
                )

                if result < 0:

                    raise ValueError(
                        'Could not insert completed PDF text.'
                    )

        if not count:

            raise ValueError(
                'No matching PDF blanks could be filled. '
                'Use a simple text-based form.'
            )

        # save the completed pdf
        Path(output_path).parent.mkdir(
            parents=True,
            exist_ok=True
        )

        document.save(
            output_path,
            garbage=4,
            deflate=True
        )

    return count