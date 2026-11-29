# Romanian ID scanner — phase 1

Person 1: image_processor.py (scan_document and process_image).
Person 2: roi_extractor.py, ocr_extractor.py; later doc_generator.py.
Shared: app.py, template, testing and presentation. The app and document generator are planned for phase 2 and are not yet implemented.

## Setup
Python 3.10+; install dependencies: `python -m pip install -r requirements.txt`.
Install Tesseract separately and ensure its executable is on PATH. Install the `ron` and `eng` language packs. On Windows if necessary set `pytesseract.pytesseract.tesseract_cmd` to the actual installed executable path. Check with `tesseract --list-langs`.

## Integration
```python
from image_processor import process_image
from ocr_extractor import extract_data
result = process_image(image_bytes)
if result['success']:
    fields = extract_data(result['rois'])
    # result['stages'], result['roi_overlay'], result['face'] for the UI
    # fields['data'], fields['warnings'], fields['cnp_valid'] for the editable form
```

Only old-format upright 2-line ID cards are in scope. ROI boxes are initial estimates and must be calibrated against synthetic/authorized examples. If the card is upside down use rotate_180=True. CNP validation checks the checksum, not identity or authenticity; MRZ validates the document number checksum, not the entire MRZ. Names may lose diacritics. Never log actual personal information or commit real ID photos. Run locally and use mock/authorized examples. No OCR accuracy claims until tested.

Run `python -m unittest discover -s tests` for synthetic checks.
