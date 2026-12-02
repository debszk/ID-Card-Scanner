import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from roi_extractor import (
    load_image,
    prepare_image,
    extract_face
)

from ocr_extractor import (
    process_ocr,
    validate_cnp,
    FIELDS
)

from document_analyzer import analyze_document

from doc_generator import (
    fill_word_document,
    prepare_data
)

from pdf_generator import fill_pdf_document


# configure the page
st.set_page_config(
    page_title='ID Card Scanner',
    page_icon='📄',
    layout='wide'
)

st.title('ID Card Scanner')

st.caption(
    'Local OCR and document completion | '
    'Classic Romanian ID card'
)

st.info(
    'Use a clear, upright, fully visible card '
    'and a simple text-based form. '
    'Use only data you are authorized to process. '
    'No external OCR API is used.'
)


LABELS = {
    'last_name': 'Last name',
    'first_name': 'First name',
    'cnp': 'CNP',
    'series': 'Series',
    'number': 'Number',
    'address': 'Address',
    'issued_by': 'Issued by',
    'issue_date': 'Issue date',
    'expiry_date': 'Expiry date'
}


epoch = st.session_state.get('upload_epoch', 0)

left, right = st.columns(2)


# upload the image
with left:

    uploaded_image = st.file_uploader(
        'Upload ID image',
        type=['jpg', 'jpeg', 'png'],
        key=f'image_upload_{epoch}'
    )


# upload the document
with right:

    uploaded_document = st.file_uploader(
        'Upload a blank document',
        type=['docx', 'pdf'],
        key=f'document_upload_{epoch}'
    )


# identify changes to the uploaded files
image_id = hashlib.sha256(
    uploaded_image.getvalue()
).hexdigest() if uploaded_image else None

document_id = hashlib.sha256(
    uploaded_document.getvalue()
).hexdigest() if uploaded_document else None


# reset the results when the image changes
if st.session_state.get('image_id') != image_id:

    for key in list(st.session_state.keys()):

        if key.startswith('field_') or key in (
            'ocr_result',
            'processed_image',
            'generated',
            'reviewed'
        ):

            del st.session_state[key]

    st.session_state['image_id'] = image_id


# reset the generated document when the input changes
if st.session_state.get('document_id') != document_id:

    st.session_state.pop('generated', None)
    st.session_state.pop('reviewed', None)

    st.session_state['document_id'] = document_id


# extract the information
if uploaded_image and st.button(
    'Extract information',
    type='primary'
):

    try:

        with st.spinner('Processing image locally...'):

            image = prepare_image(
                load_image(
                    uploaded_image.getvalue()
                )
            )

            st.session_state['processed_image'] = image

            result = process_ocr(image)

            st.session_state['ocr_result'] = result

            for key, value in result['data'].items():

                st.session_state['field_' + key] = value

            st.session_state.pop('generated', None)
            st.session_state.pop('reviewed', None)

    except Exception as error:

        st.session_state.pop('ocr_result', None)
        st.session_state.pop('generated', None)

        st.error(f'Extraction failed: {error}')


result = st.session_state.get('ocr_result')


if result:

    # display the image processing results
    with st.expander('Image processing debug'):

        st.image(
            result['text_detection'],
            channels='BGR',
            caption='Detected text'
        )

        cols = st.columns(3)

        rois = result['rois'].copy()

        face = extract_face(
            st.session_state['processed_image']
        )

        if face is not None:

            rois['face'] = face

        for i, (key, roi) in enumerate(rois.items()):

            if roi is not None and roi.size:

                cols[i % 3].image(
                    roi,
                    channels='BGR',
                    caption=key
                )

    # display the ocr warnings
    for warning in result['warnings']:

        st.warning(warning)

    # display the mrz information
    if result['mrz_data']:

        with st.expander('MRZ comparison (review only)'):

            st.json(result['mrz_data'])

    st.subheader('Review extracted information')

    # reset the confirmation when a field is edited
    def invalidate():

        st.session_state.pop('generated', None)
        st.session_state['reviewed'] = False

    cols = st.columns(2)

    # create editable fields
    for i, key in enumerate(FIELDS):

        cols[i % 2].text_input(
            LABELS[key],
            key='field_' + key,
            on_change=invalidate
        )

    data = {
        key: st.session_state.get(
            'field_' + key, ''
        ).strip()

        for key in FIELDS
    }

    # check the corrected cnp
    if data['cnp'] and not validate_cnp(data['cnp']):

        st.error(
            'CNP control digit is invalid. '
            'Please correct it.'
        )

    st.caption(
        'Checksum checks do not prove the identity '
        'or authenticity of the card.'
    )

    # analyze the uploaded document
    if uploaded_document:

        suffix = Path(
            uploaded_document.name
        ).suffix.lower()

        try:

            with TemporaryDirectory() as directory:

                source = Path(directory) / (
                    'input' + suffix
                )

                source.write_bytes(
                    uploaded_document.getvalue()
                )

                analysis = analyze_document(source)

            st.write(
                'Detected document fields:',
                ', '.join(analysis['detected_fields'])
                or 'none'
            )

            prepared = prepare_data(data)

            missing = [
                k for k in analysis['detected_fields']
                if not prepared.get(k)
            ]

            if missing:

                st.warning(
                    'These blanks will stay empty: '
                    + ', '.join(missing)
                )

            # confirm the reviewed information
            confirmed = st.checkbox(
                'I have reviewed the data and confirm '
                'document completion.',
                key='reviewed'
            )

            invalid = bool(
                data['cnp']
                and not validate_cnp(data['cnp'])
            )

            # generate the completed document
            if st.button(
                'Generate document',
                disabled=(
                    not confirmed
                    or invalid
                    or not analysis['detected_fields']
                )
            ):

                st.session_state.pop(
                    'generated', None
                )

                with TemporaryDirectory() as directory:

                    source = Path(directory) / (
                        'input' + suffix
                    )

                    output = Path(directory) / (
                        'completed' + suffix
                    )

                    source.write_bytes(
                        uploaded_document.getvalue()
                    )

                    generator = (
                        fill_word_document
                        if suffix == '.docx'
                        else fill_pdf_document
                    )

                    count = generator(
                        source,
                        output,
                        data
                    )

                    st.session_state['generated'] = (
                        output.read_bytes(),
                        'completed' + suffix,
                        count
                    )

        except Exception as error:

            st.error(
                f'Document processing failed: {error}'
            )

    # download the generated document
    if st.session_state.get('generated'):

        content, filename, count = (
            st.session_state['generated']
        )

        st.success(
            f'Filled {count} blanks. '
            'Review the downloaded document.'
        )

        st.download_button(
            'Download completed document',
            content,
            file_name=filename,
            mime=(
                'application/pdf'
                if filename.endswith('.pdf')
                else
                'application/vnd.openxmlformats-officedocument.wordprocessingml.document'
            )
        )


# clear all session data
if st.button('Clear session data'):

    for key in list(st.session_state.keys()):

        del st.session_state[key]

    st.session_state['upload_epoch'] = epoch + 1

    st.rerun()