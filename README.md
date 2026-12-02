# ID Card Scanner

University project for the Image Processing course.

The application extracts information from Romanian ID cards using classical image processing techniques and OCR. The extracted information can be reviewed and used to automatically complete Word and PDF documents.

## Technologies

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

## Installation

Install Tesseract OCR with the Romanian and English languages.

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