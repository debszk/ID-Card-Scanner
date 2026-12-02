import os
import shutil
import unicodedata
from pathlib import Path
from statistics import median

import cv2
import numpy as np
import pytesseract

CARD_WIDTH = 1000
CARD_HEIGHT = 700

# use the installed tesseract executable
exe = os.getenv('TESSERACT_CMD') or shutil.which('tesseract')
if not exe and Path(r'C:\Program Files\Tesseract-OCR\tesseract.exe').is_file():
    exe = r'C:\Program Files\Tesseract-OCR\tesseract.exe'
if exe:
    pytesseract.pytesseract.tesseract_cmd = exe


def normalize_word(text):
    return ''.join(c for c in unicodedata.normalize('NFD', text.lower())
                   if unicodedata.category(c) != 'Mn')


def load_image(source):
    raw = np.frombuffer(source, dtype=np.uint8) if isinstance(source, bytes) else np.fromfile(str(source), dtype=np.uint8)
    image = cv2.imdecode(raw, cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError('Could not read the image.')
    return image


def prepare_image(image):
    # optional integration with the perspective correction module
    try:
        from image_processor import process_image
    except ModuleNotFoundError as error:
        if error.name != 'image_processor':
            raise
        process_image = None

    if process_image is not None:
        image = process_image(image)
        if not isinstance(image, np.ndarray) or image.size == 0:
            raise ValueError('process_image must return a processed image.')

    if image.ndim == 2:
        image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)

    # preserve the aspect ratio instead of stretching the card
    h, w = image.shape[:2]
    scale = min(1.0, 1800 / max(h, w))

    return cv2.resize(
        image, None, fx=scale, fy=scale,
        interpolation=cv2.INTER_AREA
    ) if scale < 1 else image.copy()


def preprocess_image(image, method='clahe'):

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    if method == 'clahe':
        gray = cv2.createCLAHE(
            clipLimit=2.0,
            tileGridSize=(8, 8)
        ).apply(gray)

    elif method == 'otsu':
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        gray = cv2.threshold(
            gray, 0, 255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )[1]

    scale = max(1.0, min(3.0, 1800 / gray.shape[1]))

    return cv2.resize(
        gray, None, fx=scale, fy=scale,
        interpolation=cv2.INTER_CUBIC
    ), scale


def detect_text_regions(image, method='clahe'):

    processed, scale = preprocess_image(image, method)

    result = pytesseract.image_to_data(
        processed,
        lang='ron+eng',
        config='--psm 11',
        output_type=pytesseract.Output.DICT
    )

    regions = []

    for i, raw in enumerate(result['text']):

        text = raw.strip()
        confidence = float(result['conf'][i])

        if not text or confidence < 15:
            continue

        x = int(result['left'][i] / scale)
        y = int(result['top'][i] / scale)
        w = max(1, round(result['width'][i] / scale))
        h = max(1, round(result['height'][i] / scale))

        regions.append(dict(
            text=text,
            normalized_text=normalize_word(text),
            x=x,
            y=y,
            width=w,
            height=h,
            confidence=confidence
        ))

    return regions


def group_text_lines(regions):

    # group words by their vertical centers
    if not regions:
        return []

    typical = median(r['height'] for r in regions)
    groups = []

    for region in sorted(
        regions,
        key=lambda r: r['y'] + r['height'] / 2
    ):

        center = region['y'] + region['height'] / 2

        candidates = [
            g for g in groups
            if abs(center - g['center']) <= max(
                2,
                0.48 * max(
                    typical,
                    min(region['height'], g['height'])
                )
            )
        ]

        if candidates:

            group = min(
                candidates,
                key=lambda g: abs(center - g['center'])
            )

            group['words'].append(region)

            group['center'] = median(
                w['y'] + w['height'] / 2
                for w in group['words']
            )

            group['height'] = median(
                w['height'] for w in group['words']
            )

        else:

            groups.append(dict(
                words=[region],
                center=center,
                height=region['height']
            ))

    lines = []

    for group in sorted(groups, key=lambda g: g['center']):

        words = sorted(
            group['words'],
            key=lambda r: r['x']
        )

        lines.append(dict(
            words=words,
            text=' '.join(w['text'] for w in words),
            center=group['center'],
            height=group['height']
        ))

    return lines


def crop_words(image, words, padding=None):

    # crop using the detected text boundaries
    if not words:
        return None

    if padding is None:
        padding = max(
            2,
            round(median(w['height'] for w in words) * 0.15)
        )

    x1 = max(0, min(w['x'] for w in words) - padding)
    y1 = max(0, min(w['y'] for w in words) - padding)

    x2 = min(
        image.shape[1],
        max(w['x'] + w['width'] for w in words) + padding
    )

    y2 = min(
        image.shape[0],
        max(w['y'] + w['height'] for w in words) + padding
    )

    if x2 > x1 and y2 > y1:
        return image[y1:y2, x1:x2].copy()

    return None


def visualize_text_regions(image, regions=None):

    result = image.copy()

    if regions is None:
        regions = detect_text_regions(image)

    for r in regions:

        cv2.rectangle(
            result,
            (r['x'], r['y']),
            (r['x'] + r['width'], r['y'] + r['height']),
            (180, 0, 180),
            2
        )

    return result


def extract_rois(image, text_regions=None):

    # use the same field detection as the ocr module
    from ocr_extractor import locate_fields

    regions = (
        detect_text_regions(image)
        if text_regions is None
        else text_regions
    )

    _, boxes = locate_fields(group_text_lines(regions))

    return {
        key: crop_words(image, words)
        for key, words in boxes.items()
        if words
    }


def extract_face(image):

    # detect the portrait
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    cascade = cv2.CascadeClassifier(
        cv2.data.haarcascades +
        'haarcascade_frontalface_default.xml'
    )

    if cascade.empty():
        raise ValueError('Could not load the haar cascade.')

    faces = cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(40, 40)
    )

    if not len(faces):
        return None

    x, y, w, h = max(
        faces,
        key=lambda f: f[2] * f[3]
    )

    return image[
        max(0, y - int(.35 * h)):
        min(image.shape[0], y + int(1.30 * h)),

        max(0, x - int(.25 * w)):
        min(image.shape[1], x + int(1.25 * w))
    ].copy()


if __name__ == '__main__':

    import matplotlib.pyplot as plt

    # test all images
    for path in sorted(Path('images').glob('*')):

        if path.suffix.lower() not in {'.jpg', '.jpeg', '.png'}:
            continue

        image = prepare_image(load_image(path))
        regions = detect_text_regions(image)

        results = {
            'original': image,
            'text detection': visualize_text_regions(image, regions)
        }

        results.update(extract_rois(image, regions))

        face = extract_face(image)

        if face is not None:
            results['face'] = face

        fig, axes = plt.subplots(
            (len(results) + 2) // 3,
            3,
            figsize=(16, 10),
            squeeze=False
        )

        for ax in axes.flat:
            ax.axis('off')

        for ax, (name, roi) in zip(axes.flat, results.items()):

            ax.set_title(name)

            if roi is not None:
                ax.imshow(
                    cv2.cvtColor(roi, cv2.COLOR_BGR2RGB)
                )

        fig.suptitle(path.name)
        plt.tight_layout()
        plt.show()