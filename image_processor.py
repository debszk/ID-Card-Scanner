"""
IDVision - Image Processing Module

Document scanner for classic Romanian identity cards.

Pipeline:
1. Image loading and resizing
2. Grayscale conversion
3. Gaussian Blur
4. Canny Edge Detection
5. Document contour detection
6. Perspective transformation
7. Shadow removal and OCR enhancement
8. ROI segmentation
9. Haar Cascade face detection
"""

from pathlib import Path

import cv2
import numpy as np


# document dimensions
WARP_WIDTH = 1000
WARP_HEIGHT = 700

MAX_IMAGE_SIZE = 1600


# default regions of interest
# format: (x1, y1, x2, y2)
ROI_BOXES = {
    "cnp": (300, 130, 590, 165),
    "nume": (300, 195, 540, 225),
    "prenume": (300, 248, 650, 280),
    "adresa": (300, 400, 750, 440),
    "mrz": (10, 540, 990, 695)
}


# load an image from a path, bytes or numpy array
def load_image(source):

    if isinstance(source, np.ndarray):

        image = source.copy()

        if image.ndim == 2:

            image = cv2.cvtColor(
                image,
                cv2.COLOR_GRAY2BGR
            )

        elif image.ndim == 3 and image.shape[2] == 4:

            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGRA2BGR
            )

    else:

        if isinstance(source, (str, Path)):

            data = Path(source).read_bytes()

        else:

            data = source

        image_array = np.frombuffer(
            data,
            dtype=np.uint8
        )

        image = cv2.imdecode(
            image_array,
            cv2.IMREAD_COLOR
        )

    if image is None or image.size == 0:

        raise ValueError(
            "Could not load the image."
        )

    if image.dtype != np.uint8:

        raise ValueError(
            "The image must have uint8 data type."
        )

    return image


# resize the image while preserving its aspect ratio
def resize_image(image, max_size=MAX_IMAGE_SIZE):

    height, width = image.shape[:2]

    largest_dimension = max(height, width)

    if largest_dimension <= max_size:

        return image.copy()

    scale = max_size / largest_dimension

    new_width = int(width * scale)
    new_height = int(height * scale)

    resized = cv2.resize(
        image,
        (new_width, new_height),
        interpolation=cv2.INTER_AREA
    )

    return resized


# order the four document corners
def order_points(points):

    points = np.asarray(
        points,
        dtype=np.float32
    ).reshape(4, 2)

    ordered = np.zeros(
        (4, 2),
        dtype=np.float32
    )

    # top left and bottom right
    sums = points.sum(axis=1)

    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]

    # top right and bottom left
    differences = points[:, 1] - points[:, 0]

    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]

    return ordered


# detect the document contour
def find_document_contour(edges):

    contours, _ = cv2.findContours(
        edges.copy(),
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # sort the contours by area
    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    image_area = (
        edges.shape[0] * edges.shape[1]
    )

    min_area = 0.12 * image_area

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < min_area:

            break

        perimeter = cv2.arcLength(
            contour,
            True
        )

        epsilon = 0.02 * perimeter

        approx = cv2.approxPolyDP(
            contour,
            epsilon,
            True
        )

        # look for a convex quadrilateral
        if len(approx) == 4:

            if cv2.isContourConvex(approx):

                points = order_points(
                    approx.reshape(4, 2)
                )

                return points, contour

    return None, None


# correct the perspective of the document
def warp_document(image, points):

    points = order_points(points)

    destination_points = np.array(
        [
            [0, 0],
            [WARP_WIDTH - 1, 0],
            [WARP_WIDTH - 1, WARP_HEIGHT - 1],
            [0, WARP_HEIGHT - 1]
        ],
        dtype=np.float32
    )

    # calculate the perspective transformation matrix
    matrix = cv2.getPerspectiveTransform(
        points,
        destination_points
    )

    warped = cv2.warpPerspective(
        image,
        matrix,
        (WARP_WIDTH, WARP_HEIGHT),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

    return warped


# reduce shadows and uneven illumination
def remove_shadows(gray):

    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (31, 31)
    )

    # estimate the background
    background = cv2.morphologyEx(
        gray,
        cv2.MORPH_CLOSE,
        kernel
    )

    # smooth the estimated background
    background = cv2.GaussianBlur(
        background,
        (31, 31),
        0
    )

    # avoid division by zero
    background = np.maximum(
        background,
        1
    ).astype(np.uint8)

    # normalize the image intensity
    normalized = cv2.divide(
        gray,
        background,
        scale=255
    )

    return normalized, background


# prepare the corrected image for ocr
def enhance_for_ocr(warped):

    # convert the image to grayscale
    gray = cv2.cvtColor(
        warped,
        cv2.COLOR_BGR2GRAY
    )

    # remove shadows
    normalized, background = remove_shadows(
        gray
    )

    # apply adaptive thresholding
    binary = cv2.adaptiveThreshold(
        normalized,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    # apply a morphological operation
    morph_kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (2, 2)
    )

    clean = cv2.morphologyEx(
        binary,
        cv2.MORPH_OPEN,
        morph_kernel
    )

    return {
        "warped_gray": gray,
        "background": background,
        "normalized": normalized,
        "binary": binary,
        "clean": clean
    }


# extract the regions of interest
def crop_rois(image, boxes=None):

    if boxes is None:

        boxes = ROI_BOXES

    height, width = image.shape[:2]

    overlay = image.copy()

    rois = {}

    for name, coordinates in boxes.items():

        x1, y1, x2, y2 = coordinates

        # keep the coordinates inside the image
        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))

        y1 = max(0, min(y1, height))
        y2 = max(0, min(y2, height))

        if x2 <= x1 or y2 <= y1:

            rois[name] = None

            continue

        # crop the selected region
        roi = image[
            y1:y2,
            x1:x2
        ].copy()

        rois[name] = roi

        # draw the region for visualization
        cv2.rectangle(
            overlay,
            (x1, y1),
            (x2, y2),
            (0, 180, 255),
            2
        )

        cv2.putText(
            overlay,
            name,
            (x1 + 5, y1 + 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 180, 255),
            2
        )

    return rois, overlay


# detect the portrait using haar cascade
def detect_face(warped):

    gray = cv2.cvtColor(
        warped,
        cv2.COLOR_BGR2GRAY
    )

    height, width = gray.shape[:2]

    # search in the left part of the id card
    search_width = int(width * 0.40)

    search_region = gray[
        0:height,
        0:search_width
    ]

    # improve the contrast
    equalized = cv2.equalizeHist(
        search_region
    )

    cascade_path = (
        cv2.data.haarcascades
        + "haarcascade_frontalface_default.xml"
    )

    face_cascade = cv2.CascadeClassifier(
        cascade_path
    )

    if face_cascade.empty():

        raise RuntimeError(
            "Could not load the Haar Cascade classifier."
        )

    # detect the faces
    faces = face_cascade.detectMultiScale(
        equalized,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(45, 45)
    )

    if len(faces) == 0:

        return None, None

    # select the largest detected face
    x, y, w, h = max(
        faces,
        key=lambda box: box[2] * box[3]
    )

    # add extra space around the face
    margin_x = int(w * 0.20)
    margin_y = int(h * 0.30)

    x1 = max(0, x - margin_x)
    y1 = max(0, y - margin_y)

    x2 = min(
        search_width,
        x + w + margin_x
    )

    y2 = min(
        height,
        y + h + margin_y
    )

    face_crop = warped[
        y1:y2,
        x1:x2
    ].copy()

    face_box = (
        x1,
        y1,
        x2,
        y2
    )

    return face_crop, face_box


# main image processing pipeline
def process_image(
    source,
    rotate_180=False,
    roi_boxes=None,
    already_cropped=False
):

    result = {
        "success": False,
        "error": None,
        "stages": {},
        "rois": {},
        "face": None,
        "face_box": None,
        "roi_overlay": None,
        "document_mode": None
    }

    try:

        # 1. load image
        original = load_image(source)

        result["stages"]["original"] = original

        # 2. resize image
        resized = resize_image(original)

        result["stages"]["resized"] = resized

        # 3. grayscale conversion
        gray = cv2.cvtColor(
            resized,
            cv2.COLOR_BGR2GRAY
        )

        result["stages"]["gray"] = gray

        # 4. gaussian blur
        blurred = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        result["stages"]["blurred"] = blurred

        # 5. canny edge detection
        canny = cv2.Canny(
            blurred,
            50,
            150
        )

        result["stages"]["canny"] = canny

        # 6. connect the edges
        close_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (5, 5)
        )

        connected_edges = cv2.morphologyEx(
            canny,
            cv2.MORPH_CLOSE,
            close_kernel
        )

        result["stages"]["connected_edges"] = connected_edges

        # 7. document detection
        contour_image = resized.copy()

        if already_cropped:

            # use the entire image if the card is already cropped
            warped = cv2.resize(
                original,
                (WARP_WIDTH, WARP_HEIGHT),
                interpolation=cv2.INTER_CUBIC
            )

            result["document_mode"] = "already_cropped"

        else:

            # find the document contour
            points, contour = find_document_contour(
                connected_edges
            )

            if points is None:

                result["error"] = (
                    "Document not detected. "
                    "If the image is already cropped, "
                    "enable the already cropped option."
                )

                result["stages"]["contour"] = contour_image

                return result

            # draw the document contour
            cv2.polylines(
                contour_image,
                [points.astype(np.int32)],
                True,
                (0, 255, 0),
                3
            )

            # draw the four corners
            for point in points:

                x, y = point.astype(int)

                cv2.circle(
                    contour_image,
                    (x, y),
                    8,
                    (0, 0, 255),
                    -1
                )

            # 8. scale the corners to the original image
            original_height, original_width = (
                original.shape[:2]
            )

            resized_height, resized_width = (
                resized.shape[:2]
            )

            scale_x = original_width / resized_width
            scale_y = original_height / resized_height

            original_points = points * np.array(
                [scale_x, scale_y],
                dtype=np.float32
            )

            # 9. perspective transformation
            warped = warp_document(
                original,
                original_points
            )

            result["document_mode"] = "perspective_corrected"

        result["stages"]["contour"] = contour_image

        # rotate the document if needed
        if rotate_180:

            warped = cv2.rotate(
                warped,
                cv2.ROTATE_180
            )

        result["stages"]["warped"] = warped

        # 10. image enhancement
        enhanced = enhance_for_ocr(
            warped
        )

        result["stages"].update(
            enhanced
        )

        # 11. extract the regions of interest
        roi_images = {}

        for image_name in [
            "binary",
            "normalized",
            "clean"
        ]:

            rois, _ = crop_rois(
                enhanced[image_name],
                roi_boxes
            )

            roi_images[image_name] = rois

        # extract the color regions
        color_rois, roi_overlay = crop_rois(
            warped,
            roi_boxes
        )

        result["rois"] = {
            "binary": roi_images["binary"],
            "normalized": roi_images["normalized"],
            "clean": roi_images["clean"],
            "color": color_rois
        }

        result["roi_overlay"] = roi_overlay

        result["stages"]["roi_overlay"] = roi_overlay

        # 12. haar cascade face detection
        face_crop, face_box = detect_face(
            warped
        )

        result["face"] = face_crop

        result["face_box"] = face_box

        face_overlay = warped.copy()

        if face_box is not None:

            x1, y1, x2, y2 = face_box

            cv2.rectangle(
                face_overlay,
                (x1, y1),
                (x2, y2),
                (0, 255, 0),
                3
            )

        result["stages"]["face_detection"] = face_overlay

        # 13. return all the results
        result["success"] = True

        return result

    except Exception as error:

        result["error"] = str(error)

        return result