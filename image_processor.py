"""person 1: document detection and image enhancement."""
from pathlib import Path
import cv2
import numpy as np

WIDTH, HEIGHT = 1000, 700


def load_image(source):
    # accepts a path, uploaded bytes or an existing bgr image
    if isinstance(source, np.ndarray):
        image = source.copy()
        if image.ndim == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
        elif image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(image, cv2.COLOR_BGRA2BGR)
    else:
        data = Path(source).read_bytes() if isinstance(source, (str, Path)) else source
        image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None or image.ndim != 3 or image.shape[2] != 3 or image.dtype != np.uint8:
        raise ValueError('expected a valid 8-bit image')
    return image


def resize_image(image, max_side=1400):
    h, w = image.shape[:2]
    scale = min(1.0, max_side / max(h, w))
    return cv2.resize(image, (max(1, round(w*scale)), max(1, round(h*scale))),
                      interpolation=cv2.INTER_AREA)


def order_points(points):
    # sort cyclically around the centre, then start at top left
    points = np.asarray(points, dtype=np.float32).reshape(4, 2)
    centre = points.mean(axis=0)
    angles = np.arctan2(points[:, 1]-centre[1], points[:, 0]-centre[0])
    points = points[np.argsort(angles)]
    points = np.roll(points, -int(np.argmin(points.sum(axis=1))), axis=0)
    return points  # tl, tr, br, bl for an upright document


def find_document(edges):
    contours, _ = cv2.findContours(edges.copy(), cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    for contour in sorted(contours, key=cv2.contourArea, reverse=True):
        if cv2.contourArea(contour) < 0.12 * edges.size:
            break
        perimeter = cv2.arcLength(contour, True)
        approx = cv2.approxPolyDP(contour, 0.02 * perimeter, True)
        if len(approx) == 4 and cv2.isContourConvex(approx):
            return order_points(approx)
    return None


def warp_document(image, points):
    points = order_points(points)
    # make the longer edge horizontal; 180-degree orientation is still manual
    horizontal = np.linalg.norm(points[1]-points[0]) + np.linalg.norm(points[2]-points[3])
    vertical = np.linalg.norm(points[3]-points[0]) + np.linalg.norm(points[2]-points[1])
    if vertical > horizontal:
        points = np.roll(points, -1, axis=0)
    target = np.float32([[0,0], [WIDTH-1,0], [WIDTH-1,HEIGHT-1], [0,HEIGHT-1]])
    matrix = cv2.getPerspectiveTransform(points, target)
    return cv2.warpPerspective(image, matrix, (WIDTH, HEIGHT))


def enhance_document(warped):
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    # estimate slow variations in background illumination
    background = cv2.morphologyEx(gray, cv2.MORPH_CLOSE, np.ones((31,31), np.uint8))
    background = cv2.GaussianBlur(background, (31,31), 0)
    normalized = cv2.divide(gray, np.maximum(background, 1), scale=255)
    binary = cv2.adaptiveThreshold(normalized, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                   cv2.THRESH_BINARY, 31, 11)
    # opening on white foreground removes isolated dark specks
    clean = cv2.bitwise_not(cv2.morphologyEx(cv2.bitwise_not(binary), cv2.MORPH_OPEN,
                                             np.ones((2,2), np.uint8)))
    return {'warped_gray': gray, 'background': background, 'normalized': normalized,
            'binary': binary, 'clean': clean}


def scan_document(source, rotate_180=False):
    original = load_image(source)
    resized = resize_image(original)
    gray = cv2.cvtColor(resized, cv2.COLOR_BGR2GRAY)
    blurred = cv2.GaussianBlur(gray, (5,5), 0)
    canny = cv2.Canny(blurred, 50, 150)
    connected = cv2.morphologyEx(canny, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8))
    points = find_document(connected)
    overlay = resized.copy()
    stages = {'original': original, 'resized': resized, 'gray': gray, 'blurred': blurred,
              'canny': canny, 'connected_edges': connected, 'contour': overlay}
    if points is None:
        return {'success': False, 'error': 'No document contour detected. Retake the photo.',
                'stages': stages}
    cv2.polylines(overlay, [points.astype(np.int32)], True, (0,200,0), 3)
    # warp from original resolution rather than the smaller edge-detection image
    scaled = points * np.float32([original.shape[1]/resized.shape[1],
                                  original.shape[0]/resized.shape[0]])
    warped = warp_document(original, scaled)
    if rotate_180:
        warped = cv2.rotate(warped, cv2.ROTATE_180)
    stages['warped'] = warped
    stages.update(enhance_document(warped))
    return {'success': True, 'error': '', 'stages': stages}


def process_image(source, rotate_180=False):
    # integration point: person 2 supplies the segmentation module
    from roi_extractor import extract_rois
    result = scan_document(source, rotate_180)
    if result['success']:
        s = result['stages']
        result.update(extract_rois(s['warped'], s['binary'], s['normalized'], s['clean']))
    return result
