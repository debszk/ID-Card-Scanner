# ID Card Scanner

University project for the Image Processing course.

The application extracts information from Romanian ID cards using classical image processing techniques and OCR. The extracted information can be reviewed and used to automatically complete Word and PDF documents.

## Technologies - all in requirements.tx

- Python
- OpenCV
- NumPy
- Tesseract OCR
- Matplotlib
- python-docx
- PyMuPDF
- Streamlit

## Image processing techniques

- Grayscale conversion
- CLAHE
- Bicubic interpolation
- Gaussian Blur
- Otsu Thresholding
- Dynamic text region detection
- Text line grouping
- Haar Cascade face detection

## Features

- Automatic text detection without fixed field coordinates
- Information extraction using OCR
- CNP control digit validation
- MRZ parsing and expiry date validation
- Automatic document field detection
- Word and PDF document completion
- Editable extracted information
- Interactive Streamlit interface


## Prerequisites: Tesseract OCR

This project requires the **Tesseract OCR** engine installed on your system (in addition to the Python `pytesseract` wrapper).

### 1. Windows
1. Download and run the Windows installer from [UB Mannheim Tesseract](https://github.com).
2. During installation, expand **Additional language data (download)** and select **Romanian** (`ron`) so the scanner can accurately read Romanian diacritics alongside English (`ron+eng`). *(If Romanian is not installed, the app automatically falls back to English `eng`.)*
3. Keep the default installation path (`C:\Program Files\Tesseract-OCR\tesseract.exe`) or add it to your system `PATH`—the app detects both automatically.
   * *Optional:* If you installed Tesseract in a custom folder, set the `TESSERACT_CMD` environment variable to the full path of your `tesseract.exe`.

### 2. Linux (Ubuntu / Debian)
Install Tesseract along with the Romanian language pack:
```bash
sudo apt update
sudo apt install tesseract-ocr tesseract-ocr-ron
```

### 3. macOS
Install Tesseract (which includes all language packs by default) via Homebrew:
```bash
brew install tesseract
```


## Installation - for the python dependencies

Install the Python dependencies:

```powershell
python -m pip install -r requirements.txt
```

## Running the application

```powershell
python -m streamlit run app.py --server.address localhost
```

## Testing

Test the image segmentation:

```powershell
python roi_extractor.py
```

Test OCR on all images:

```powershell
python test_images.py
```

Run the unit tests:

```powershell
python -m unittest discover -s tests -v
```

## Limitations

The application currently supports classic Romanian ID cards and simple documents containing blank fields represented by underscores.

Images should be clear, upright and fully visible. Perspective correction requires the image_processor.py module.

OCR results must be reviewed before document generation. Control digit validation does not establish document authenticity.

Scanned PDF documents and complex document layouts are not supported.

## Privacy

The application processes information locally without external OCR APIs. Personal documents and ID card images should not be uploaded to the repository.