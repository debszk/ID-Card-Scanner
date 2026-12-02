import sys
import tempfile
import unittest

from pathlib import Path

sys.path.insert(
    0,
    str(Path(__file__).resolve().parents[1])
)

from docx import Document
import pymupdf as fitz

from document_analyzer import (
    detect_fields,
    analyze_document
)

from doc_generator import fill_word_document
from pdf_generator import fill_pdf_document

from ocr_extractor import (
    validate_cnp,
    parse_mrz,
    mrz_checksum,
    normalize_date,
    locate_fields
)

from roi_extractor import (
    group_text_lines,
    normalize_word
)


# synthetic document used for testing
FORM = (
    'Subsemnatul/a, __________, domiciliat/ă în __________, '
    'seria ____ nr. ________, eliberată de __________ la data de ________, '
    'valabilă până la data de ________, având codul numeric personal ____________.'
)

DATA = dict(
    last_name='TEST',
    first_name='DEMO',
    cnp='',
    series='ZZ',
    number='000000',
    address='Adresa fictivă',
    issued_by='Instituție TEST',
    issue_date='01.01.2024',
    expiry_date='01.01.2034'
)


class ProjectTests(unittest.TestCase):

    def test_validation(self):

        self.assertFalse(
            validate_cnp('0000000000000')
        )

        self.assertFalse(
            validate_cnp('123')
        )

        self.assertEqual(
            normalize_date('01.01.24'),
            '01.01.2024'
        )

        self.assertEqual(
            normalize_date('31.02.24'),
            ''
        )

        expiry = '340101'

        mrz = parse_mrz(
            f'IDROUTEST<<DEMO<<<<\n'
            f'ZZ000000<0ROU000101F{expiry}'
            f'{mrz_checksum(expiry)}0000000'
        )

        self.assertTrue(mrz['expiry_valid'])

        self.assertEqual(
            mrz['first_name'],
            'DEMO'
        )


    def test_dynamic_lines(self):

        # synthetic bounding boxes
        rows = [
            [(30, 'Nume/Nom/Last name')],
            [(30, 'TEST')],
            [(30, 'Prenume/Prenom/First name')],
            [(30, 'DEMO')],
            [(30, 'Domiciliu/Adresse/Address')],
            [(30, 'Adresa'), (85, 'fictiva')],
            [(30, 'Emisa de'), (240, 'Valabilitate')],
            [(30, 'Institutie'), (240, '01.01.24-01.01.2034')]
        ]

        # test different scales and positions
        for scale, offset in [(1, 0), (2, 125)]:

            regions = [

                dict(
                    text=t,
                    normalized_text=normalize_word(t),
                    x=x * scale + offset,
                    y=i * 24 * scale + offset,
                    width=len(t) * 5 * scale,
                    height=12 * scale,
                    confidence=95
                )

                for i, row in enumerate(rows)
                for x, t in row
            ]

            data, boxes = locate_fields(
                group_text_lines(regions)
            )

            self.assertEqual(
                data['last_name'], 'TEST'
            )

            self.assertEqual(
                data['first_name'], 'DEMO'
            )

            self.assertEqual(
                data['address'], 'Adresa fictiva'
            )

            self.assertEqual(
                data['issued_by'], 'Institutie'
            )

            self.assertEqual(
                data['expiry_date'], '01.01.2034'
            )

            self.assertIn(
                'validity_dates', boxes
            )


    def test_form_detection(self):

        fields = [

            f['field']

            for f in detect_fields(
                FORM
                + '\nData, Semnătura,\n'
                + '_______ _______'
            )
        ]

        self.assertEqual(fields, [

            'full_name',
            'address',
            'series',
            'number',
            'issued_by',
            'issue_date',
            'expiry_date',
            'cnp',
            'document_date',
            'signature'
        ])


    def test_generators(self):

        with tempfile.TemporaryDirectory() as folder:

            folder = Path(folder)

            # test the word generator
            doc = Document()

            doc.add_paragraph(FORM)
            doc.add_paragraph('Data, Semnătura,')
            doc.add_paragraph('________ ________')

            source = folder / 'source.docx'
            out = folder / 'out.docx'

            doc.save(source)

            self.assertEqual(
                len(analyze_document(source)['detected_fields']),
                8
            )

            self.assertEqual(
                fill_word_document(source, out, DATA),
                7
            )

            text = '\n'.join(
                p.text
                for p in Document(out).paragraphs
            )

            self.assertIn('TEST DEMO', text)

            self.assertIn(
                '________ ________', text
            )

            # test the pdf generator
            source = folder / 'source.pdf'
            out = folder / 'out.pdf'

            from pdf_generator import get_font

            with fitz.open() as pdf:

                page = pdf.new_page()

                page.insert_textbox(
                    fitz.Rect(50, 50, 545, 250),
                    FORM,
                    fontsize=12,
                    fontname='TestFont',
                    fontfile=get_font()
                )

                page.insert_textbox(
                    fitz.Rect(50, 300, 545, 350),
                    'Data, Semnătura,\n________ ________',
                    fontsize=12,
                    fontname='TestFont',
                    fontfile=get_font()
                )

                pdf.save(source)

            self.assertEqual(
                fill_pdf_document(source, out, DATA),
                7
            )

            with fitz.open(out) as pdf:

                text = '\n'.join(
                page.get_text()
                for page in pdf
            )

            # normalize whitespace extracted from the pdf
            text = ' '.join(text.split())

            # normalize spaces in the extracted pdf text
            text = text.replace('\xa0', ' ')
                    
            self.assertIn('TEST DEMO', text)
            self.assertIn('Adresa fictivă', text)
            self.assertIn('Semnătura', text)


if __name__ == '__main__':

    unittest.main()