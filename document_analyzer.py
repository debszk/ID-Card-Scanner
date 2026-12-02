import re
from pathlib import Path

from docx import Document
import pymupdf as fitz

from roi_extractor import normalize_word


# match the label before a blank
FIELD_PATTERNS = {
    'full_name': r'(?:subsemnatul(?:/a)?|subsemnata|nume(?:le)?\s+si\s+prenume(?:le)?|nume\s+complet)',
    'last_name': r'(?:nume(?:le)?(?:\s+de\s+familie)?)',
    'first_name': r'(?:prenume(?:le)?)',
    'address': r'(?:domiciliat(?:/a)?\s+in|domiciliata\s+in|domiciliu(?:l)?|adresa(?:\s+de\s+domiciliu)?)',
    'series': r'(?:seria|serie)',
    'number': r'(?:nr\.?|numar(?:ul)?)',
    'issued_by': r'(?:eliberat(?:a)?\s+de|emis(?:a)?\s+de|autoritate(?:a)?\s+emitenta)',
    'expiry_date': r'(?:valabil(?:a)?\s+pana\s+la(?:\s+data\s+de)?|data\s+expirarii)',
    'issue_date': r'(?:data\s+eliberarii|data\s+emiterii|eliberat(?:a)?\s+la\s+data\s+de|la\s+data\s+de)',
    'cnp': r'(?:codul\s+numeric\s+personal|cod\s+numeric\s+personal|cnp)',
    'document_date': r'data',
    'signature': r'semnatura'
}

SKIP = {
    'unknown',
    'signature',
    'document_date',
    'address_continuation'
}


def detect_fields(text):

    fields = []
    previous_end = 0
    previous_field = ''

    # find all blank spaces represented by underscores
    for match in re.finditer(r'_{2,}', text):

        context = text[previous_end:match.start()]

        label = ' '.join(
            normalize_word(context).split()
        )

        label = label.rstrip(' :;,.-')

        choices = []

        for field, pattern in FIELD_PATTERNS.items():

            m = re.search(
                r'(?<!\w)(?:' + pattern + r')$',
                label
            )

            if m:
                choices.append((len(m.group()), field))

        field = max(choices)[1] if choices else 'unknown'

        # detect a second line for the address
        if not label and previous_field in (
            'address', 'address_continuation'
        ):

            field = 'address_continuation'

        # keep the date and signature empty
        if re.search(
            r'\bdata\s*,?\s*semnatura$',
            label
        ):

            field = 'document_date'

        elif not label and previous_field == 'document_date':

            field = 'signature'

        fields.append(dict(
            field=field,
            context=context,
            start=match.start(),
            end=match.end(),
            length=len(match.group())
        ))

        previous_end = match.end()
        previous_field = field

    return fields


def get_paragraphs(document):

    # read paragraphs and table cells in document order
    from docx.oxml.ns import qn
    from docx.text.paragraph import Paragraph
    from docx.table import Table

    def walk(parent, element):

        for child in element:

            if child.tag == qn('w:p'):

                yield Paragraph(child, parent)

            elif child.tag == qn('w:tbl'):

                table = Table(child, parent)
                seen = set()

                for row in table.rows:

                    for cell in row.cells:

                        if cell._tc in seen:
                            continue

                        seen.add(cell._tc)

                        yield from walk(cell, cell._tc)

    yield from walk(document, document.element.body)


def analyze_document(path):

    path = Path(path)
    suffix = path.suffix.lower()

    # read a word document
    if suffix == '.docx':

        text = '\n'.join(
            p.text
            for p in get_paragraphs(Document(path))
        )

    # read a pdf document
    elif suffix == '.pdf':

        with fitz.open(path) as doc:

            text = '\n'.join(
                p.get_text()
                for p in doc
            )

    else:

        raise ValueError(
            'Only DOCX and PDF files are supported.'
        )

    if not text.strip():

        raise ValueError(
            'The document has no selectable text. '
            'Scanned PDFs are not supported.'
        )

    fields = detect_fields(text)

    return dict(
        format=suffix[1:],
        text=text,
        fields=fields,
        detected_fields=list(dict.fromkeys(
            f['field']
            for f in fields
            if f['field'] not in SKIP
        ))
    )