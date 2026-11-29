"""person 2: fixed regions and haar cascade face detection."""
import cv2

# initial estimates, not calibrated: x1, y1, x2, y2 on 1000 x 700
# adjust these boxes using the roi overlay on a synthetic sample
ROI_BOXES = {
    'cnp': (360, 100, 980, 210),
    'nume': (300, 190, 980, 285),
    'prenume': (300, 260, 980, 355),
    'adresa': (300, 380, 980, 545),
    'mrz': (15, 540, 985, 695),
}


def detect_face(warped):
    gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
    # search the left side to reduce false detections of the ghost image
    left = gray[:, :int(gray.shape[1]*0.40)]
    cascade = cv2.CascadeClassifier(cv2.data.haarcascades + 'haarcascade_frontalface_default.xml')
    if cascade.empty():
        raise RuntimeError('haar cascade could not be loaded')
    faces = cascade.detectMultiScale(cv2.equalizeHist(left), scaleFactor=1.1,
                                     minNeighbors=5, minSize=(45,45))
    if len(faces) == 0:
        return None, None
    x,y,w,h = max(faces, key=lambda b: b[2]*b[3])
    # add a small margin around the detected face
    x1, y1 = max(0,x-w//4), max(0,y-h//3)
    x2, y2 = min(left.shape[1],x+w+w//4), min(left.shape[0],y+h+h//3)
    return warped[y1:y2,x1:x2].copy(), (x1,y1,x2,y2)


def extract_rois(warped, binary, normalized, clean, boxes=None):
    boxes = ROI_BOXES if boxes is None else boxes
    overlay = warped.copy()
    rois = {}
    for name, (x1,y1,x2,y2) in boxes.items():
        rois[name] = {key: img[y1:y2,x1:x2].copy() for key,img in
                      [('binary',binary), ('gray',normalized), ('clean',clean)]}
        cv2.rectangle(overlay, (x1,y1), (x2,y2), (40,160,240), 2)
        cv2.putText(overlay, name, (x1+4,y1+20), cv2.FONT_HERSHEY_SIMPLEX, .55, (40,160,240), 2)
    face, box = detect_face(warped)
    if box is not None:
        cv2.rectangle(overlay, box[:2], box[2:], (0,200,0), 2)
    return {'rois': rois, 'face': face, 'roi_overlay': overlay}
