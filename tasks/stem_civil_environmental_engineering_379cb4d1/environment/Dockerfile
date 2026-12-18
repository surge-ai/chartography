FROM python:3.12-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    ca-certificates \
    curl \
    file \
    jq \
    tesseract-ocr \
    tesseract-ocr-eng \
    tesseract-ocr-osd \
    libgl1 \
    libglx-mesa0 \
    libglvnd0 \
    && rm -rf /var/lib/apt/lists/*

# Image inspection, OCR, PDF rendering, and calculations/interpolation from
# chart values. Versions match the default task image.
RUN pip install --no-cache-dir \
    Pillow==12.2.0 \
    numpy==2.4.4 \
    scipy==1.17.1 \
    opencv-python-headless==5.0.0.93 \
    pytesseract==0.3.13 \
    PyMuPDF==1.27.2.3

RUN python -c "from PIL import Image; import numpy as np; import cv2; import fitz; \
    from scipy.interpolate import interp1d; import pytesseract; \
    image = Image.new('RGB', (16, 16), 'white'); \
    assert cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY).shape == (16, 16); \
    assert float(interp1d([0, 1], [0, 2])(0.5)) == 1.0; \
    languages = pytesseract.get_languages(config=''); \
    assert 'eng' in languages; \
    assert 'osd' in languages; \
    pytesseract.image_to_string(image); \
    document = fitz.open(); document.new_page(); \
    assert document.load_page(0).get_pixmap().width > 0; \
    document.close()"

COPY initial_workspace/ /app/
