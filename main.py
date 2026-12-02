from pathlib import Path
import argparse

from roi_extractor import load_image, prepare_image

from ocr_extractor import (
    process_ocr,
    validate_cnp,
    FIELDS
)

from document_analyzer import analyze_document
from doc_generator import fill_word_document
from pdf_generator import fill_pdf_document


def main():

    parser = argparse.ArgumentParser(
        description='Local ID card scanner'
    )

    parser.add_argument('image', nargs='?')
    parser.add_argument('document', nargs='?')

    args = parser.parse_args()

    # get the image and document
    image = args.image or input(
        'Image path: '
    ).strip('"')

    document = Path(
        args.document or input(
            'Document path: '
        ).strip('"')
    )

    # process the image and extract the information
    result = process_ocr(
        prepare_image(load_image(image))
    )

    for warning in result['warnings']:

        print('Warning:', warning)

    data = result['data'].copy()

    print(
        'Review each value. '
        'Enter keeps the detected value.'
    )

    # allow the user to correct the information
    for key in FIELDS:

        answer = input(
            f'{key} [{data[key]}]: '
        ).strip()

        if answer:
            data[key] = answer

    # validate the reviewed cnp
    if data['cnp'] and not validate_cnp(data['cnp']):

        print(
            'Invalid CNP control digit. '
            'Correct the data before generating.'
        )

        return

    # analyze the document
    analysis = analyze_document(document)

    print(
        'Detected fields:',
        ', '.join(analysis['detected_fields'])
    )

    if input(
        'Confirm the reviewed data and generate? [y/N]: '
    ).lower() != 'y':

        return

    output = Path('output') / (
        document.stem
        + '_completed'
        + document.suffix
    )

    # choose the correct document generator
    generator = (
        fill_word_document
        if document.suffix.lower() == '.docx'
        else fill_pdf_document
    )

    count = generator(
        document,
        output,
        data
    )

    print(
        f'Filled {count} blanks. Saved to {output}'
    )


if __name__ == '__main__':

    main()