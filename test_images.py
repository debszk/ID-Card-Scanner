from pathlib import Path
from textwrap import fill

import cv2
import matplotlib.pyplot as plt

from roi_extractor import process_card
from ocr_extractor import process_ocr


# fields to display
FIELDS = [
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


# display an image
def show_image(ax, image, title):

    ax.set_title(
        title,
        fontsize=10
    )

    ax.axis('off')

    if image is None or image.size == 0:

        ax.text(
            0.5,
            0.5,
            'Not detected',
            ha='center',
            va='center',
            color='firebrick'
        )

        return

    if image.ndim == 2:

        ax.imshow(
            image,
            cmap='gray'
        )

    else:

        ax.imshow(
            cv2.cvtColor(
                image,
                cv2.COLOR_BGR2RGB
            )
        )


# get the test images
paths = [
    path
    for path in Path('images').glob('*')

    if path.suffix.lower() in [
        '.jpg',
        '.jpeg',
        '.png'
    ]
]


print(f'Found {len(paths)} images')


# test each id card
for path in sorted(paths):

    print(
        f'\nProcessing: {path.name}'
    )

    try:

        # apply the image processing pipeline
        pipeline = process_card(
            str(path)
        )

        image = pipeline['stages']['warped']

        # extract the information
        result = process_ocr(
            image,
            pipeline
        )

        data = result['data']

        rois = result['rois']

        # create the figure
        fig, axes = plt.subplots(
            5,
            3,
            figsize=(19, 14)
        )

        axes = axes.flatten()

        for ax in axes:
            ax.axis('off')

        # display the corrected image
        show_image(
            axes[0],
            image,
            'Perspective corrected image'
        )

        # display the fixed roi overlay
        show_image(
            axes[1],
            pipeline['roi_overlay'],
            'ROI overlay'
        )

        # display automatic text detection
        show_image(
            axes[2],
            result['text_detection'],
            'Automatic text detection'
        )

        # display the individual fields
        for i, key in enumerate(
            FIELDS,
            start=3
        ):

            title = key

            if key in data:

                value = (
                    data[key]
                    or 'Missing'
                )

                title += '\n' + fill(
                    value,
                    width=45
                )

                source = result['sources'].get(
                    key,
                    'not detected'
                )

                title += '\n' + source

            if key == 'cnp':

                title += (
                    '\nValid control digit: '
                    + str(result['cnp_valid'])
                )

            if key == 'mrz':

                title += (
                    '\nValid expiry: '
                    + str(
                        result['mrz_expiry_valid']
                    )
                )

            if key == 'face':

                title += (
                    '\nDetected: '
                    + str(
                        result['face'] is not None
                    )
                )

            show_image(
                axes[i],
                rois.get(key),
                title
            )

        # display the clean image
        show_image(
            axes[14],
            pipeline['stages']['clean'],
            'Clean image'
        )

        fig.suptitle(
            f'ID Card Scanner - {path.name}',
            fontsize=16
        )

        plt.tight_layout(
            rect=(0, 0, 1, 0.96)
        )

        # display the detection status
        for key, value in data.items():

            status = (
                'detected'
                if value
                else 'missing'
            )

            print(
                f'  {key}: {status}'
            )

        print(
            '  CNP valid:',
            result['cnp_valid']
        )

        print(
            '  MRZ expiry valid:',
            result['mrz_expiry_valid']
        )

        # display the warnings
        for warning in result['warnings']:

            print(
                '  Warning:',
                warning
            )

        plt.show()

        plt.close(fig)

    except Exception as error:

        print(
            f'Error: {error}'
        )