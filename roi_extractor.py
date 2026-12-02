import os
import re
import shutil
import unicodedata

from pathlib import Path
from statistics import median
from tesseract_config import OCR_LANG


import cv2
import numpy as np
import pytesseract

from image_processor import (
    process_image,
    crop_rois,
    enhance_for_ocr,
    detect_face
)


CARD_WIDTH = 1000
CARD_HEIGHT = 700


# coordinates on the perspective corrected card
ROI_BOXES = {
    'cnp': (335, 130, 620, 173),

    'last_name': (300, 190, 680, 235),
    'first_name': (300, 241, 720, 287),

    'series': (575, 104, 650, 150),
    'number': (660, 104, 835, 153),

    'series_number': (570, 104, 845, 155),

    'address': (300, 390, 975, 475),

    'issued_by': (300, 480, 675, 535),

    'issue_date': (680, 480, 845, 535),
    'expiry_date': (815, 480, 1000, 535),

    'validity_dates': (675, 480, 1000, 535),

    'mrz': (10, 535, 990, 695)
}


# configure tesseract
exe = os.getenv('TESSERACT_CMD')

if not exe:
    exe = shutil.which('tesseract')

if not exe:

    windows_path = Path(
        r'C:\Program Files\Tesseract-OCR\tesseract.exe'
    )

    if windows_path.is_file():
        exe = str(windows_path)

if exe:
    pytesseract.pytesseract.tesseract_cmd = exe


# normalize text without removing the original value
def normalize_word(text):

    text = unicodedata.normalize(
        'NFD',
        text.lower()
    )

    return ''.join(
        char for char in text
        if unicodedata.category(char) != 'Mn'
    )


# load an image from a path or bytes
def load_image(source):

    if isinstance(source, np.ndarray):

        return source.copy()

    if isinstance(source, bytes):

        raw = np.frombuffer(
            source,
            dtype=np.uint8
        )

    else:

        raw = np.fromfile(
            str(source),
            dtype=np.uint8
        )

    image = cv2.imdecode(
        raw,
        cv2.IMREAD_COLOR
    )

    if image is None:
        raise ValueError('Could not load the image.')

    return image


# apply the image processing pipeline
def process_card(
    source,
    rotate_180=False,
    already_cropped=False
):

    result = process_image(
        source,
        rotate_180=rotate_180,
        roi_boxes=ROI_BOXES,
        already_cropped=already_cropped
    )

    if not result['success']:

        raise ValueError(
            result.get('error')
            or 'The document could not be detected.'
        )

    return result


# return only the corrected image
def prepare_image(image):

    result = process_card(image)

    return result['stages']['warped']


# extract the color regions
def extract_rois(image, text_regions=None):

    rois, _ = crop_rois(
        image,
        ROI_BOXES
    )

    return rois


# extract all preprocessing variants
def get_roi_variants(image):

    enhanced = enhance_for_ocr(image)

    variants = {}

    variants['color'], _ = crop_rois(
        image,
        ROI_BOXES
    )

    for method in [
        'normalized',
        'binary',
        'clean'
    ]:

        variants[method], _ = crop_rois(
            enhanced[method],
            ROI_BOXES
        )

    return variants


# detect the portrait
def extract_face(image):

    face, _ = detect_face(image)

    return face


# detect text regions automatically
def detect_text_regions(image, method='clahe'):

    if image.ndim == 3:

        gray = cv2.cvtColor(
            image,
            cv2.COLOR_BGR2GRAY
        )

    else:

        gray = image.copy()

    # improve local contrast
    if method == 'clahe':

        clahe = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        )

        gray = clahe.apply(gray)

    # apply otsu thresholding
    elif method == 'otsu':

        gray = cv2.GaussianBlur(
            gray,
            (3, 3),
            0
        )

        gray = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )[1]

    # enlarge the image for text detection
    scale = 2

    scaled = cv2.resize(
        gray,
        None,
        fx=scale,
        fy=scale,
        interpolation=cv2.INTER_CUBIC
    )

    result = pytesseract.image_to_data(
        scaled,
        lang=OCR_LANG,
        config='--psm 11',
        output_type=pytesseract.Output.DICT
    )

    regions = []

    for i, raw in enumerate(result['text']):

        text = raw.strip()

        confidence = float(
            result['conf'][i]
        )

        if not text or confidence < 15:
            continue

        regions.append({
            'text': text,
            'normalized_text': normalize_word(text),
            'x': result['left'][i] // scale,
            'y': result['top'][i] // scale,
            'width': max(
                1,
                result['width'][i] // scale
            ),
            'height': max(
                1,
                result['height'][i] // scale
            ),
            'confidence': confidence
        })

    return regions


# group detected words into text lines
def group_text_lines(regions):

    if not regions:
        return []

    typical = median(
        word['height']
        for word in regions
    )

    groups = []

    for word in sorted(
        regions,
        key=lambda w: w['y'] + w['height'] / 2
    ):

        center = (
            word['y'] + word['height'] / 2
        )

        candidates = [
            group
            for group in groups
            if abs(
                center - group['center']
            ) <= max(2, typical * 0.45)
        ]

        if candidates:

            group = min(
                candidates,
                key=lambda g: abs(
                    center - g['center']
                )
            )

            group['words'].append(word)

            group['center'] = median(
                w['y'] + w['height'] / 2
                for w in group['words']
            )

        else:

            groups.append({
                'words': [word],
                'center': center
            })

    lines = []

    for group in sorted(
        groups,
        key=lambda g: g['center']
    ):

        words = sorted(
            group['words'],
            key=lambda w: w['x']
        )

        lines.append({
            'words': words,
            'text': ' '.join(
                w['text'] for w in words
            ),
            'center': group['center'],
            'height': median(
                w['height'] for w in words
            )
        })

    return lines


# crop a dynamically detected text region
def crop_words(image, words, padding=None):

    if not words:
        return None

    if padding is None:

        padding = max(
            3,
            round(
                median(
                    w['height'] for w in words
                ) * 0.2
            )
        )

    x1 = max(
        0,
        min(w['x'] for w in words) - padding
    )

    y1 = max(
        0,
        min(w['y'] for w in words) - padding
    )

    x2 = min(
        image.shape[1],
        max(
            w['x'] + w['width']
            for w in words
        ) + padding
    )

    y2 = min(
        image.shape[0],
        max(
            w['y'] + w['height']
            for w in words
        ) + padding
    )

    if x2 <= x1 or y2 <= y1:
        return None

    return image[y1:y2, x1:x2].copy()


# visualize automatic text detection
def visualize_text_regions(image, regions=None):

    result = image.copy()

    if regions is None:

        regions = detect_text_regions(image)

    for word in regions:

        x = word['x']
        y = word['y']

        cv2.rectangle(
            result,
            (x, y),
            (
                x + word['width'],
                y + word['height']
            ),
            (180, 0, 180),
            2
        )

    return result


# test the segmentation
if __name__ == '__main__':

    import argparse
    import matplotlib.pyplot as plt

    parser = argparse.ArgumentParser()

    parser.add_argument(
        '--cropped',
        action='store_true'
    )

    args = parser.parse_args()

    for path in sorted(
        Path('images').glob('*')
    ):

        if path.suffix.lower() not in [
            '.jpg',
            '.jpeg',
            '.png'
        ]:
            continue

        try:

            result = process_card(
                str(path),
                already_cropped=args.cropped
            )

            image = result['stages']['warped']

            rois = result['rois']['color']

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
                'mrz'
            ]

            images = {
                'corrected image': image,
                'roi overlay': result['roi_overlay']
            }

            for field in fields:

                images[field] = rois.get(field)

            images['face'] = result['face']

            fig, axes = plt.subplots(
                5,
                3,
                figsize=(18, 13)
            )

            for ax in axes.flat:
                ax.axis('off')

            for ax, (name, roi) in zip(
                axes.flat,
                images.items()
            ):

                ax.set_title(name)

                if roi is not None:

                    if roi.ndim == 2:

                        ax.imshow(
                            roi,
                            cmap='gray'
                        )

                    else:

                        ax.imshow(
                            cv2.cvtColor(
                                roi,
                                cv2.COLOR_BGR2RGB
                            )
                        )

            fig.suptitle(path.name)

            plt.tight_layout()
            plt.show()

        except Exception as error:

            print(
                f'{path.name}: {error}'
            )