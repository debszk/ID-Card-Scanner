
"""
IDVision - Image Processing Module
---------------------------------
Document scanner for romanian passport

Pipeline:
1. Image loading and resizing
2. Grayscale + Gaussian Blur + Canny
3. Document contour detection
4. Perspective transformation
5. Shadow removal and OCR enhancement
6. ROI segmentation
7. Haar Cascade face detection

Input:
    - file path
    - bytes (for example Streamlit UploadedFile.getvalue())
    - OpenCV BGR image

Output:
    Dictionary cu:
    - success / error
    - stages: all intermediate images
    - rois: the cropped zones
    - face: photo detected
    - roi_overlay: images for visualizing the ROIs
"""

from pathlib import Path

import cv2
import numpy as np


# ---------------------------------------------------------
# CONSTANTS
# ---------------------------------------------------------

# Dimensiunea finala ceruta pentru documentul indreptat.
WARP_WIDTH = 1000
WARP_HEIGHT = 700

# Dimensiunea maxima a imaginii pentru detectarea conturului.
# Redimensionarea reduce timpul de procesare pentru fotografii mari.
MAX_IMAGE_SIZE = 1600


# ---------------------------------------------------------
# ROI CONFIGURATION
# ---------------------------------------------------------
# Coordonate initiale pentru buletinul romanesc vechi.
# Format: (x1, y1, x2, y2)
#
# IMPORTANT:
# Aceste coordonate trebuie ajustate dupa testarea pe imagini.
# Nu sunt garantate pentru toate versiunile buletinului.

ROI_BOXES = {  # (margine dreapta, margine sus, margine stanga, margine jos)
    "cnp": (300, 130, 590, 165),
    "nume": (300, 195, 540, 225),
    "prenume": (300, 248, 650, 280),
    "adresa": (300, 400, 750, 440), 
    "mrz": (10, 540, 990, 695),
}


# ---------------------------------------------------------
# IMAGE LOADING
# ---------------------------------------------------------

def load_image(source):
    """
    Incarca o imagine din:
    - path
    - bytes
    - numpy.ndarray BGR

    Returneaza imagine OpenCV BGR, uint8.
    """

    if isinstance(source, np.ndarray):
        image = source.copy()

        # Daca imaginea este grayscale, o convertim in BGR.
        if image.ndim == 2:
            image = cv2.cvtColor(
                image,
                cv2.COLOR_GRAY2BGR
            )

        # Daca imaginea are canal alpha, eliminam alpha.
        elif image.ndim == 3 and image.shape[2] == 4:
            image = cv2.cvtColor(
                image,
                cv2.COLOR_BGRA2BGR
            )

    else:
        # Citire din path sau din bytes.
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

    if image is None:
        raise ValueError(
            "Imaginea nu a putut fi incarcata."
        )

    if image.dtype != np.uint8:
        raise ValueError(
            "Imaginea trebuie sa aiba tipul uint8."
        )

    return image


# ---------------------------------------------------------
# IMAGE RESIZING
# ---------------------------------------------------------

def resize_image(image, max_size=MAX_IMAGE_SIZE):
    """
    Redimensioneaza imaginea pastrand aspect ratio.

    Nu mareste imaginile mici.
    """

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


# ---------------------------------------------------------
# CORNER ORDERING
# ---------------------------------------------------------

def order_points(points):
    """
    Ordoneaza cele 4 puncte:
    top-left, top-right, bottom-right, bottom-left.

    Metoda foloseste suma si diferenta coordonatelor.
    """

    points = np.asarray(
        points,
        dtype=np.float32
    ).reshape(4, 2)

    ordered = np.zeros(
        (4, 2),
        dtype=np.float32
    )

    # Suma x + y:
    # minim -> top-left
    # maxim -> bottom-right
    sums = points.sum(axis=1)

    ordered[0] = points[np.argmin(sums)]
    ordered[2] = points[np.argmax(sums)]

    # Diferenta y - x:
    # minim -> top-right
    # maxim -> bottom-left
    differences = points[:, 1] - points[:, 0]

    ordered[1] = points[np.argmin(differences)]
    ordered[3] = points[np.argmax(differences)]

    return ordered


# ---------------------------------------------------------
# DOCUMENT CONTOUR DETECTION
# ---------------------------------------------------------

def find_document_contour(edges):
    """
    Cauta cel mai mare contur convex cu 4 puncte.

    Returneaza:
        points: cele 4 colturi
        contour: conturul original

    Daca nu gaseste documentul:
        return None, None
    """

    contours, _ = cv2.findContours(
        edges.copy(),
        cv2.RETR_LIST,
        cv2.CHAIN_APPROX_SIMPLE
    )

    # Sortam contururile descrescator dupa suprafata.
    contours = sorted(
        contours,
        key=cv2.contourArea,
        reverse=True
    )

    image_area = edges.shape[0] * edges.shape[1]

    # Documentul trebuie sa ocupe cel putin 12% din imagine.
    # Pragul elimina contururile mici, de exemplu text sau obiecte.
    min_area = 0.12 * image_area

    for contour in contours:

        area = cv2.contourArea(contour)

        if area < min_area:
            break

        perimeter = cv2.arcLength(
            contour,
            True
        )

        # 0.02 reprezinta aproximativ 2% din perimetru.
        # Valoarea permite simplificarea conturului fara
        # pierderea formei generale a documentului.
        epsilon = 0.02 * perimeter

        approx = cv2.approxPolyDP(
            contour,
            epsilon,
            True
        )

        # Documentul trebuie sa aiba 4 colturi.
        if len(approx) == 4:

            # Verificam daca poligonul este convex.
            if cv2.isContourConvex(approx):

                points = order_points(
                    approx.reshape(4, 2)
                )

                return points, contour

    return None, None


# ---------------------------------------------------------
# PERSPECTIVE TRANSFORMATION
# ---------------------------------------------------------

def warp_document(image, points):
    """
    Aplica Perspective Transform pentru a indrepta documentul.

    Output:
        Imagine BGR de 1000 x 700 pixeli.
    """

    points = order_points(points)

    # Punctele destinatie reprezinta un dreptunghi perfect.
    destination_points = np.array(
        [
            [0, 0],
            [WARP_WIDTH - 1, 0],
            [WARP_WIDTH - 1, WARP_HEIGHT - 1],
            [0, WARP_HEIGHT - 1],
        ],
        dtype=np.float32
    )

    # Calculam matricea de transformare perspectiva.
    matrix = cv2.getPerspectiveTransform(
        points,
        destination_points
    )

    # Aplicam transformarea.
    warped = cv2.warpPerspective(
        image,
        matrix,
        (WARP_WIDTH, WARP_HEIGHT),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(255, 255, 255)
    )

    return warped


# ---------------------------------------------------------
# SHADOW REMOVAL
# ---------------------------------------------------------

def remove_shadows(gray):
    """
    Reduce umbrele si iluminarea neuniforma.

    Metoda:
    1. MORPH_CLOSE estimeaza fundalul local.
    2. GaussianBlur netezeste estimarea fundalului.
    3. cv2.divide normalizeaza intensitatea.

    Input:
        grayscale image

    Output:
        normalized image, background image
    """

    # Kernel mare pentru estimarea variatiilor lente
    # de iluminare. 31x31 este un punct de pornire.
    # Poate fi marit pentru umbre mai largi.
    kernel = cv2.getStructuringElement(
        cv2.MORPH_RECT,
        (31, 31)
    )

    background = cv2.morphologyEx(
        gray,
        cv2.MORPH_CLOSE,
        kernel
    )

    # GaussianBlur cu sigma=0 calculeaza automat sigma
    # in functie de dimensiunea kernelului.
    background = cv2.GaussianBlur(
        background,
        (31, 31),
        0
    )

    # Evitam impartirea la zero.
    background = np.maximum(
        background,
        1
    ).astype(np.uint8)

    # Normalizeaza imaginea folosind fundalul estimat.
    normalized = cv2.divide(
        gray,
        background,
        scale=255
    )

    return normalized, background


# ---------------------------------------------------------
# OCR IMAGE ENHANCEMENT
# ---------------------------------------------------------

def enhance_for_ocr(warped):
    """
    Pregateste imaginea indreptata pentru OCR.

    Returneaza toate imaginile intermediare.
    """

    # BGR -> Grayscale.
    gray = cv2.cvtColor(
        warped,
        cv2.COLOR_BGR2GRAY
    )

    # Reducem umbrele si iluminarea neuniforma.
    normalized, background = remove_shadows(
        gray
    )

    # Adaptive Threshold:
    # blockSize=31: dimensiunea vecinatatii locale.
    # C=11: valoare scazuta din media locala.
    #
    # GAUSSIAN_C foloseste o medie ponderata gaussian.
    # Este utila cand iluminarea variaza intre regiuni.
    binary = cv2.adaptiveThreshold(
        normalized,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY,
        31,
        11
    )

    # Morphological Opening:
    # elimina zgomotul mic, izolat.
    #
    # Kernel 2x2 este relativ conservator si reduce
    # riscul de a distruge caracterele subtiri.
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


# ---------------------------------------------------------
# ROI EXTRACTION
# ---------------------------------------------------------

def crop_rois(image, boxes=None):
    """
    Decupeaza zonele fixe ale buletinului.

    Returneaza:
        rois: dictionar cu imaginile decupate
        overlay: imagine color cu dreptunghiurile ROI
    """

    if boxes is None:
        boxes = ROI_BOXES

    height, width = image.shape[:2]

    overlay = image.copy()
    rois = {}

    for name, coordinates in boxes.items():

        x1, y1, x2, y2 = coordinates

        # Limitam coordonatele la dimensiunea imaginii.
        x1 = max(0, min(x1, width))
        x2 = max(0, min(x2, width))

        y1 = max(0, min(y1, height))
        y2 = max(0, min(y2, height))

        if x2 <= x1 or y2 <= y1:
            rois[name] = None
            continue

        # Decuparea zonei.
        roi = image[y1:y2, x1:x2].copy()

        rois[name] = roi

        # Dreptunghi pentru debug.
        cv2.rectangle(
            overlay,
            (x1, y1),
            (x2, y2),
            (0, 180, 255),
            2
        )

        # Eticheta ROI.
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


# ---------------------------------------------------------
# HAAR CASCADE FACE DETECTION
# ---------------------------------------------------------

def detect_face(warped):
    """
    Detecteaza fata titularului folosind Haar Cascade.

    Cauta in partea stanga a buletinului pentru a reduce
    detectiile false asupra fotografiei fantoma sau textului.

    Returneaza:
        face_crop
        face_box
    """

    gray = cv2.cvtColor(
        warped,
        cv2.COLOR_BGR2GRAY
    )

    height, width = gray.shape[:2]

    # Cautam in aproximativ 40% din partea stanga.
    # Aceasta presupunere este specifica layout-ului vechi.
    search_width = int(width * 0.40)

    search_region = gray[
        0:height,
        0:search_width
    ]

    # EqualizeHist imbunatateste contrastul local
    # inainte de detectia Haar.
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
            "Haar Cascade XML nu a putut fi incarcat."
        )

    # scaleFactor=1.1:
    # fiecare pas mareste fereastra de cautare cu 10%.
    #
    # minNeighbors=5:
    # mai multe detectii apropiate trebuie sa confirme fata.
    #
    # minSize=(45,45):
    # ignoram detectiile foarte mici.
    faces = face_cascade.detectMultiScale(
        equalized,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(45, 45)
    )

    if len(faces) == 0:
        return None, None

    # Alegem fata cu suprafata cea mai mare.
    x, y, w, h = max(
        faces,
        key=lambda box: box[2] * box[3]
    )

    # Adaugam margine pentru a include o parte
    # din zona din jurul fetei.
    margin_x = int(w * 0.20)
    margin_y = int(h * 0.30)

    x1 = max(0, x - margin_x)
    y1 = max(0, y - margin_y)

    x2 = min(search_width, x + w + margin_x)
    y2 = min(height, y + h + margin_y)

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


# ---------------------------------------------------------
# MAIN PIPELINE
# ---------------------------------------------------------

def process_image(source, rotate_180=False, roi_boxes=None):
    """
    Functia principala a modulului.

    Parameters
    ----------
    source:
        path, bytes sau imagine OpenCV BGR.

    rotate_180:
        True daca documentul este fotografiat invers.

    roi_boxes:
        dictionar optional pentru modificarea ROI-urilor.

    Returns
    -------
    result:
        dictionar cu toate imaginile si rezultatele.
    """

    result = {
        "success": False,
        "error": None,
        "stages": {},
        "rois": {},
        "face": None,
        "face_box": None,
        "roi_overlay": None
    }

    try:

        # ---------------------------------------------
        # 1. LOAD IMAGE
        # ---------------------------------------------

        original = load_image(source)

        result["stages"]["original"] = original

        # ---------------------------------------------
        # 2. RESIZE
        # ---------------------------------------------

        resized = resize_image(
            original
        )

        result["stages"]["resized"] = resized

        # ---------------------------------------------
        # 3. GRAYSCALE
        # ---------------------------------------------

        gray = cv2.cvtColor(
            resized,
            cv2.COLOR_BGR2GRAY
        )

        result["stages"]["gray"] = gray

        # ---------------------------------------------
        # 4. GAUSSIAN BLUR
        # ---------------------------------------------

        # Kernel 5x5 reduce zgomotul de imagine.
        # Este suficient de mic pentru a pastra marginile
        # principale ale documentului.
        blurred = cv2.GaussianBlur(
            gray,
            (5, 5),
            0
        )

        result["stages"]["blurred"] = blurred

        # ---------------------------------------------
        # 5. CANNY EDGE DETECTION
        # ---------------------------------------------

        # Praguri initiale:
        # 50 = prag inferior
        # 150 = prag superior
        #
        # Canny foloseste aceste praguri pentru a clasifica
        # marginile puternice si slabe.
        canny = cv2.Canny(
            blurred,
            50,
            150
        )

        result["stages"]["canny"] = canny

        # ---------------------------------------------
        # 6. CONNECT EDGES
        # ---------------------------------------------

        # MORPH_CLOSE poate conecta mici intreruperi
        # ale marginilor documentului.
        #
        # Kernel 5x5 este folosit doar pentru detectarea
        # conturului, nu pentru OCR.
        close_kernel = cv2.getStructuringElement(
            cv2.MORPH_RECT,
            (5, 5)
        )

        connected_edges = cv2.morphologyEx(
            canny,
            cv2.MORPH_CLOSE,
            close_kernel
        )

        result["stages"]["connected_edges"] = (
            connected_edges
        )

        # ---------------------------------------------
        # 7. FIND DOCUMENT CONTOUR
        # ---------------------------------------------

        points, contour = find_document_contour(
            connected_edges
        )

        contour_image = resized.copy()

        if points is None:

            result["error"] = (
                "Buletinul nu a fost detectat. "
                "Incearca o fotografie cu margini clare, "
                "fundal contrastant si fara perspectiva extrema."
            )

            result["stages"]["contour"] = contour_image

            return result

        # Desenam conturul detectat.
        cv2.polylines(
            contour_image,
            [points.astype(np.int32)],
            True,
            (0, 255, 0),
            3
        )

        # Desenam si cele patru colturi.
        for point in points:

            x, y = point.astype(int)

            cv2.circle(
                contour_image,
                (x, y),
                8,
                (0, 0, 255),
                -1
            )

        result["stages"]["contour"] = (
            contour_image
        )

        # ---------------------------------------------
        # 8. SCALE CORNERS TO ORIGINAL IMAGE
        # ---------------------------------------------

        # Conturul a fost detectat pe imaginea redimensionata.
        # Transformam coordonatele colturilor inapoi
        # la dimensiunea imaginii originale.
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

        # ---------------------------------------------
        # 9. PERSPECTIVE TRANSFORM
        # ---------------------------------------------

        warped = warp_document(
            original,
            original_points
        )

        if rotate_180:
            warped = cv2.rotate(
                warped,
                cv2.ROTATE_180
            )

        result["stages"]["warped"] = warped

        # ---------------------------------------------
        # 10. OCR ENHANCEMENT
        # ---------------------------------------------

        enhanced = enhance_for_ocr(
            warped
        )

        result["stages"].update(
            enhanced
        )

        # ---------------------------------------------
        # 11. ROI EXTRACTION
        # ---------------------------------------------

        # ROI-urile sunt decupate din imaginea binarizata,
        # imaginea normalizata si imaginea color.
        #
        # Pentru OCR este recomandata imaginea "clean"
        # sau "binary". Pentru debug se pot compara toate.
        roi_images = {}

        for image_name in (
            "binary",
            "normalized",
            "clean"
        ):

            rois, overlay = crop_rois(
                enhanced[image_name],
                roi_boxes
            )

            roi_images[image_name] = rois

        # ROI-urile color sunt utile pentru verificarea
        # coordonatelor si pentru documentul final.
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

        result["stages"]["roi_overlay"] = (
            roi_overlay
        )

        # ---------------------------------------------
        # 12. HAAR CASCADE FACE DETECTION
        # ---------------------------------------------

        face_crop, face_box = detect_face(
            warped
        )

        result["face"] = face_crop
        result["face_box"] = face_box

        # Imagine color cu dreptunghiul fetei.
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

        result["stages"]["face_detection"] = (
            face_overlay
        )

        # ---------------------------------------------
        # 13. SUCCESS
        # ---------------------------------------------

        result["success"] = True

        return result

    except Exception as error:

        result["error"] = str(error)

        return result
