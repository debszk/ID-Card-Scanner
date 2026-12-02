import os
import shutil
import pytesseract

#-----------Tesseract configurations------------------
#---this file was created in order to make the app easier for the user to access tesseract---

def configure_tesseract():
    env_cmd = os.getenv("TESSERACT_CMD")
    if env_cmd and os.path.isfile(env_cmd):
        pytesseract.pytesseract.tesseract_cmd = env_cmd
        return

    path_cmd = shutil.which("tesseract")
    if path_cmd:
        pytesseract.pytesseract.tesseract_cmd = path_cmd
        return

    common_windows_paths = [
        r"C:\Program Files\Tesseract-OCR\tesseract.exe",
        r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe",
        os.path.expandvars(r"%LOCALAPPDATA%\Programs\Tesseract-OCR\tesseract.exe"),
    ]
    for win_path in common_windows_paths:
        if os.path.isfile(win_path):
            pytesseract.pytesseract.tesseract_cmd = win_path
            return


def get_ocr_lang():
    try:
        available = pytesseract.get_languages()
        if "ron" in available and "eng" in available:
            return "ron+eng"
    except Exception:
        pass
    return "eng"


configure_tesseract()
OCR_LANG = get_ocr_lang()
