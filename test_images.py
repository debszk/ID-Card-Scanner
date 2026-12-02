from pathlib import Path
from textwrap import fill

import cv2
import matplotlib.pyplot as plt

from roi_extractor import (
    load_image,
    prepare_image,
    extract_face
)

from ocr_extractor import process_ocr


# fields to display
fields = [
    'last_name',
    'first_name',
    'cnp',
    'series',
    'number',
    'address',
    'issued_by',
    'issue_date',
    'expiry_date',
    'mrz',
    'face'
]


# get all the images
image_paths = [
    path
    for path in Path('images').iterdir()

    if path.suffix.lower() in [
        '.jpg',
        '.jpeg',
        '.png'
    ]
]


# test each image
for path in sorted(image_paths):

    try:

        # load and process the image
        image = load_image(path)

        image = prepare_image(image)

        # extract the information
        result = process_ocr(image)

        data = result['data']

        rois = result['rois'].copy()

        individual = result.get(
            'individual_ocr',
            {}
        )

        # detect the portrait
        rois['face'] = extract_face(image)

        # use the shared series and number region
        rois['series'] = rois.get(
            'series_number'
        )

        rois['number'] = rois.get(
            'series_number'
        )

        # use the shared validity region if needed
        for key in [
            'issue_date',
            'expiry_date'
        ]:

            if rois.get(key) is None:

                rois[key] = rois.get(
                    'validity_dates'
                )

        # create the figure
        fig, axes = plt.subplots(
            4,
            3,
            figsize=(19, 13)
        )

        fig.suptitle(
            f'ID Card OCR - {path.name}',
            fontsize=16
        )

        axes = axes.flatten()

        # display the original image
        axes[0].imshow(
            cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )
        )

        axes[0].set_title(
            'Original image'
        )

        axes[0].axis('off')

        # display each individual field
        for i, key in enumerate(
            fields,
            start=1
        ):

            ax = axes[i]

            roi = rois.get(key)

            # display the detected region
            if roi is not None and roi.size > 0:

                ax.imshow(
                    cv2.cvtColor(
                        roi,
                        cv2.COLOR_BGR2RGB
                    )
                )

            else:

                # display the missing regions
                ax.text(
                    0.5,
                    0.5,
                    'Not detected',
                    ha='center',
                    va='center',
                    color='firebrick',
                    fontsize=12
                )

            # display the field name
            title = key

            # display the extracted value
            if key in data:

                title += '\n' + fill(
                    data[key] or 'missing',
                    width=45
                )

            # display the individual ocr result
            if key in individual:

                title += '\nROI OCR: ' + fill(
                    individual[key] or 'missing',
                    width=45
                )

            # display the cnp validation
            if key == 'cnp':

                title += (
                    '\nValid control digit: '
                    + str(result['cnp_valid'])
                )

            # indicate the shared regions
            if key in [
                'series',
                'number'
            ]:

                title += '\n(shared ROI)'

            # display the mrz validation
            if key == 'mrz':

                title += (
                    '\nValid expiry: '
                    + str(result['mrz_expiry_valid'])
                )

            # display the portrait status
            if key == 'face':

                title += (
                    '\nDetected: '
                    + str(roi is not None)
                )

            ax.set_title(
                title,
                fontsize=9
            )

            ax.axis('off')

        # display the results
        plt.tight_layout(
            rect=(0, 0, 1, 0.95)
        )

        plt.show()

        # display the validation warnings
        print(f'\n{path.name}')

        if result['warnings']:

            for warning in result['warnings']:

                print('Warning:', warning)

        else:

            print('No validation warnings.')

    except Exception as error:

        print(
            f'{path.name}: {error}'
        )