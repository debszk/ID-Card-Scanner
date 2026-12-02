import re
from pathlib import Path

from docx import Document

from document_analyzer import (
    detect_fields,
    get_paragraphs,
    SKIP
)


def prepare_data(data):

    # prepare the information for the document
    values = {
        k: str(v or '').strip()
        for k, v in data.items()
    }

    values['full_name'] = ' '.join(
        filter(None, (
            values.get('last_name'),
            values.get('first_name')
        ))
    ) if (
        values.get('last_name')
        and values.get('first_name')
    ) else ''

    if values.get('address'):

        values['address'] = re.sub(
            r'\s+', ' ',
            values['address']
        )

    return values


def replace_text(paragraph, start, end, value):

    # replace the blank without rebuilding the paragraph
    offset = 0
    inserted = False

    for run in paragraph.runs:

        original = run.text
        stop = offset + len(original)

        if start < stop and end > offset:

            left = max(0, start - offset)
            right = min(len(original), end - offset)

            run.text = (
                original[:left]
                + (value if not inserted else '')
                + original[right:]
            )

            inserted = True

        offset = stop

    if not inserted:

        raise ValueError(
            'Unsupported Word paragraph structure.'
        )


def fill_word_document(input_path, output_path, data):

    document = Document(input_path)
    values = prepare_data(data)

    paragraphs = list(
        get_paragraphs(document)
    )

    text = '\n'.join(
        p.text for p in paragraphs
    )

    fields = detect_fields(text)

    starts = []
    offset = 0

    # calculate the position of each paragraph
    for p in paragraphs:

        starts.append(offset)
        offset += len(p.text) + 1

    count = 0

    # replace fields from the end of the document
    for field in reversed(fields):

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

        for p, start in zip(paragraphs, starts):

            if start <= field['start'] < start + len(p.text):

                replace_text(
                    p,
                    field['start'] - start,
                    field['end'] - start,
                    value
                )

                break

    if not count:

        raise ValueError(
            'No matching blanks could be filled.'
        )

    # remove extra spaces from the address paragraph
    for p in paragraphs:

        if (
            re.search(r'domicili', p.text, re.I)
            and values.get('address')
        ):

            for run in p.runs:

                run.text = re.sub(
                    r'\s{2,}',
                    ' ',
                    run.text.replace('\n', ' ')
                )

            for m in reversed(list(
                re.finditer(r'\s+([,;.])', p.text)
            )):

                replace_text(
                    p,
                    m.start(),
                    m.end(),
                    m.group(1)
                )

    # save the completed document
    Path(output_path).parent.mkdir(
        parents=True,
        exist_ok=True
    )

    document.save(output_path)

    return count


# keep the function compatible with other scripts
fill_docx_document = fill_word_document