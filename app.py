import hashlib

from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

from roi_extractor import process_card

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


# configure the application
st.set_page_config(
    page_title='ID Card Scanner',
    page_icon='📄',
    layout='wide'
)


st.title('ID Card Scanner')

st.caption(
    'Image Processing, OCR and automatic '
    'document completion'
)

st.info(
    'Upload a clear image of a classic Romanian '
    'ID card and a simple Word or PDF document.'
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


# display an opencv image
def display_image(image, caption=None):

    if image is None or image.size == 0:

        st.write('Not detected')

        return

    if image.ndim == 2:

        st.image(
            image,
            caption=caption,
            clamp=True
        )

    else:

        st.image(
            image,
            caption=caption,
            channels='BGR'
        )


# remove the previous generated document
def invalidate_document():

    st.session_state.pop(
        'generated',
        None
    )

    st.session_state['reviewed'] = False


# clear all the uploaded information
def clear_session():

    epoch = st.session_state.get(
        'upload_epoch',
        0
    )

    for key in list(
        st.session_state.keys()
    ):

        del st.session_state[key]

    st.session_state['upload_epoch'] = (
        epoch + 1
    )


epoch = st.session_state.get(
    'upload_epoch',
    0
)


# upload the image and the document
left, right = st.columns(2)

with left:

    uploaded_image = st.file_uploader(
        'Upload ID card',
        type=['jpg', 'jpeg', 'png'],
        key=f'image_{epoch}'
    )

with right:

    uploaded_document = st.file_uploader(
        'Upload a blank document',
        type=['docx', 'pdf'],
        key=f'document_{epoch}'
    )


rotate = st.checkbox(
    'Rotate card by 180 degrees',
    key=f'rotate_{epoch}'
)

already_cropped = st.checkbox(
    'Image is already cropped',
    key=f'cropped_{epoch}'
)


# identify the uploaded image
image_id = None

if uploaded_image:

    image_id = (
        hashlib.sha256(
            uploaded_image.getvalue()
        ).hexdigest(),
        rotate,
        already_cropped
    )


# identify the uploaded document
document_id = None

if uploaded_document:

    document_id = hashlib.sha256(
        uploaded_document.getvalue()
    ).hexdigest()


# reset old image results
if st.session_state.get(
    'image_id'
) != image_id:

    for key in list(
        st.session_state.keys()
    ):

        if (
            key.startswith('field_')
            or key in [
                'pipeline',
                'ocr_result',
                'generated',
                'reviewed'
            ]
        ):

            del st.session_state[key]

    st.session_state['image_id'] = image_id


# reset the generated document
if st.session_state.get(
    'document_id'
) != document_id:

    invalidate_document()

    st.session_state['document_id'] = (
        document_id
    )


# process the uploaded image
if uploaded_image and st.button(
    'Extract information',
    type='primary'
):

    try:

        with st.spinner(
            'Processing the ID card...'
        ):

            # apply the image processing pipeline
            pipeline = process_card(
                uploaded_image.getvalue(),
                rotate_180=rotate,
                already_cropped=already_cropped
            )

            image = pipeline['stages']['warped']

            # extract all the information
            result = process_ocr(
                image,
                pipeline
            )

            st.session_state['pipeline'] = (
                pipeline
            )

            st.session_state['ocr_result'] = (
                result
            )

            # initialize the editable fields
            for key, value in result['data'].items():

                st.session_state[
                    'field_' + key
                ] = value

            invalidate_document()

    except Exception as error:

        st.session_state.pop(
            'pipeline',
            None
        )

        st.session_state.pop(
            'ocr_result',
            None
        )

        invalidate_document()

        st.error(str(error))


pipeline = st.session_state.get(
    'pipeline'
)

result = st.session_state.get(
    'ocr_result'
)


if pipeline and result:

    st.divider()

    st.subheader(
        'Processed ID card'
    )

    card_col, face_col = st.columns(
        [3, 1]
    )

    with card_col:

        display_image(
            pipeline['stages']['warped'],
            'Perspective corrected image'
        )

    with face_col:

        display_image(
            result['face'],
            'Detected portrait'
        )

    # display the image processing stages
    with st.expander(
        'Image Processing stages'
    ):

        columns = st.columns(2)

        for i, (
            name,
            image
        ) in enumerate(
            pipeline['stages'].items()
        ):

            with columns[i % 2]:

                display_image(
                    image,
                    name
                )

    # display automatic text detection
    with st.expander(
        'Automatic text detection'
    ):

        display_image(
            result['text_detection'],
            'Dynamic text bounding boxes'
        )

    # display the extracted regions
    with st.expander(
        'Individual ROI regions'
    ):

        columns = st.columns(3)

        fields = FIELDS + ['mrz', 'face']

        for i, key in enumerate(fields):

            with columns[i % 3]:

                display_image(
                    result['rois'].get(key),
                    key
                )

    # display the validation results
    st.subheader('Validation')

    cnp_col, mrz_col, face_col = (
        st.columns(3)
    )

    with cnp_col:

        if result['cnp_valid']:

            st.success(
                'CNP control digit: valid'
            )

        else:

            st.warning(
                'CNP requires verification'
            )

    with mrz_col:

        if result['mrz_expiry_valid']:

            st.success(
                'MRZ expiry: valid'
            )

        else:

            st.warning(
                'MRZ expiry not verified'
            )

    with face_col:

        if result['face'] is not None:

            st.success(
                'Portrait detected'
            )

        else:

            st.warning(
                'Portrait not detected'
            )

    # display the warnings
    with st.expander(
        'OCR warnings',
        expanded=bool(
            result['warnings']
        )
    ):

        for warning in result['warnings']:

            st.warning(warning)

        if not result['warnings']:

            st.success(
                'No validation warnings'
            )

    with st.expander(
        'OCR and MRZ comparison'
    ):

        st.write(
            'Individual OCR'
        )

        st.json(
            result['individual_ocr']
        )

        st.write(
            'MRZ information'
        )

        st.json(
            result['mrz_data']
        )

        st.write(
            'Information sources'
        )

        st.json(
            result['sources']
        )

    st.caption(
        'Control digit validation does not '
        'prove document authenticity.'
    )


        # display the raw ocr results
    with st.expander('OCR Debugging', expanded=True):

        debug_rows = result.get('debug', [])

        if debug_rows:

            st.write(
                f'OCR attempts: {len(debug_rows)}'
            )

            st.dataframe(
                debug_rows,
                use_container_width=True
            )

        else:

            st.warning(
                'No debug results. Extract the information again.'
            )

            
    # allow the user to correct every value
    st.subheader(
        'Review extracted information'
    )

    columns = st.columns(2)

    for i, key in enumerate(FIELDS):

        with columns[i % 2]:

            st.text_input(
                LABELS[key],
                key='field_' + key,
                on_change=invalidate_document
            )

    data = {
        key: st.session_state.get(
            'field_' + key,
            ''
        ).strip()

        for key in FIELDS
    }

    # validate the corrected cnp
    invalid_cnp = bool(
        data['cnp']
        and not validate_cnp(
            data['cnp']
        )
    )

    if invalid_cnp:

        st.error(
            'Please correct the CNP.'
        )

    # analyze the uploaded document
    if uploaded_document:

        st.divider()

        st.subheader(
            'Document completion'
        )

        suffix = Path(
            uploaded_document.name
        ).suffix.lower()

        try:

            with TemporaryDirectory() as folder:

                source = Path(folder) / (
                    'input' + suffix
                )

                source.write_bytes(
                    uploaded_document.getvalue()
                )

                analysis = analyze_document(
                    source
                )

            st.write(
                'Detected document fields:',
                ', '.join(
                    analysis['detected_fields']
                ) or 'None'
            )

            prepared = prepare_data(
                data
            )

            missing = [
                key
                for key in analysis['detected_fields']

                if not prepared.get(key)
            ]

            if missing:

                st.warning(
                    'These fields will remain empty: '
                    + ', '.join(missing)
                )

            # confirm the reviewed data
            reviewed = st.checkbox(
                'I have reviewed the extracted information.',
                key='reviewed'
            )

            # generate the completed document
            if st.button(
                'Generate document',
                disabled=(
                    not reviewed
                    or invalid_cnp
                    or not analysis['detected_fields']
                )
            ):

                st.session_state.pop(
                    'generated',
                    None
                )

                with TemporaryDirectory() as folder:

                    folder = Path(folder)

                    source = folder / (
                        'input' + suffix
                    )

                    output = folder / (
                        'completed' + suffix
                    )

                    source.write_bytes(
                        uploaded_document.getvalue()
                    )

                    if suffix == '.docx':

                        count = fill_word_document(
                            source,
                            output,
                            data
                        )

                    else:

                        count = fill_pdf_document(
                            source,
                            output,
                            data
                        )

                    st.session_state['generated'] = {
                        'content': output.read_bytes(),
                        'filename': 'completed' + suffix,
                        'count': count
                    }

        except Exception as error:

            st.error(
                f'Document processing error: {error}'
            )

    # download the generated document
    generated = st.session_state.get(
        'generated'
    )

    if generated:

        st.success(
            f"Completed {generated['count']} fields."
        )

        filename = generated['filename']

        if filename.endswith('.pdf'):

            mime = 'application/pdf'

        else:

            mime = (
                'application/vnd.openxmlformats-'
                'officedocument.wordprocessingml.document'
            )

        st.download_button(
            'Download completed document',
            data=generated['content'],
            file_name=filename,
            mime=mime
        )


st.divider()

st.button(
    'Clear session data',
    on_click=clear_session
)