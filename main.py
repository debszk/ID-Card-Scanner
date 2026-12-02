from pathlib import Path

from roi_extractor import process_card

from ocr_extractor import (
    process_ocr,
    validate_cnp,
    FIELDS
)

from document_analyzer import analyze_document
from doc_generator import fill_word_document
from pdf_generator import fill_pdf_document


def main():

    # get the image path
    image_path = input(
        'Image path: '
    ).strip().strip('"')

    # get the document path
    document_path = Path(
        input(
            'Document path: '
        ).strip().strip('"')
    )

    if not document_path.is_file():

        print(
            'Document not found.'
        )

        return

    if document_path.suffix.lower() not in [
        '.docx',
        '.pdf'
    ]:

        print(
            'Unsupported document format.'
        )

        return

    try:

        # apply the image processing pipeline
        pipeline = process_card(
            image_path
        )

        image = pipeline['stages']['warped']

        # extract the information
        result = process_ocr(
            image,
            pipeline
        )

        data = result['data'].copy()

        # display the validation results
        print(
            '\nCNP valid:',
            result['cnp_valid']
        )

        print(
            'MRZ expiry valid:',
            result['mrz_expiry_valid']
        )

        # display the warnings
        for warning in result['warnings']:

            print(
                'Warning:',
                warning
            )

        # review the extracted information
        print(
            '\nReview the extracted information.'
        )

        print(
            'Press enter to keep the value.'
        )

        print(
            'Enter - to clear a value.\n'
        )

        for key in FIELDS:

            answer = input(
                f'{key} [{data[key]}]: '
            ).strip()

            if answer == '-':

                data[key] = ''

            elif answer:

                data[key] = answer

        # validate the reviewed cnp
        if (
            data['cnp']
            and not validate_cnp(
                data['cnp']
            )
        ):

            print(
                'Invalid CNP control digit.'
            )

            return

        # analyze the document
        analysis = analyze_document(
            document_path
        )

        print(
            '\nDetected fields:'
        )

        for field in analysis['detected_fields']:

            print(
                '-',
                field
            )

        if not analysis['detected_fields']:

            print(
                'No supported fields detected.'
            )

            return

        # confirm document completion
        confirmation = input(
            '\nGenerate the document? [y/N]: '
        ).strip().lower()

        if confirmation != 'y':

            return

        # prepare the output folder
        output_folder = Path(
            'output'
        )

        output_folder.mkdir(
            exist_ok=True
        )

        output_path = output_folder / (
            document_path.stem
            + '_completed'
            + document_path.suffix
        )

        # select the document generator
        if document_path.suffix.lower() == '.docx':

            count = fill_word_document(
                document_path,
                output_path,
                data
            )

        else:

            count = fill_pdf_document(
                document_path,
                output_path,
                data
            )

        print(
            f'\nCompleted {count} fields.'
        )

        print(
            f'Saved to: {output_path}'
        )

    except Exception as error:

        print(
            f'Error: {error}'
        )


if __name__ == '__main__':

    main()