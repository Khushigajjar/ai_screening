"""Read uploaded PDFs without extracting ZIP entries to disk."""

from contextlib import closing
from io import BytesIO
from pathlib import PurePosixPath
from zipfile import BadZipFile, ZipFile

from ranking import Resume


MAX_PDF_BYTES = 10 * 1024 * 1024
MAX_BATCH_BYTES = 50 * 1024 * 1024
MAX_PDFS = 100
MAX_PAGES = 20
DOCUMENT_SUFFIXES = {'.pdf', '.jpg', '.jpeg'}


def read_pdf(name, data, ocr=False, ocr_language='eng'):
    from pypdf import PdfReader

    if len(data) > MAX_PDF_BYTES:
        raise ValueError('PDF exceeds 10 MB.')
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise ValueError('PDF is password protected.')
    if len(reader.pages) > MAX_PAGES:
        raise ValueError('PDF exceeds 20 pages.')
    pages = tuple(page.extract_text() or '' for page in reader.pages)
    if ocr and any(sum(char.isalpha() for char in page) < 40 for page in pages):
        import pypdfium2 as pdfium
        import pytesseract

        with pdfium.PdfDocument(data) as document:
            recovered = list(pages)
            for index, text in enumerate(pages):
                if sum(char.isalpha() for char in text) < 40:
                    with closing(document[index]) as page:
                        if page.get_width() * page.get_height() > 2_000_000:
                            raise ValueError('Scanned page exceeds the OCR size limit.')
                        bitmap = page.render(scale=2)
                        try:
                            result = pytesseract.image_to_string(bitmap.to_pil(), lang=ocr_language, timeout=30)
                            recovered[index] = max((text, result), key=lambda value: sum(c.isalpha() for c in value))
                        finally:
                            bitmap.close()
            pages = tuple(recovered)
    if not any(page.strip() for page in pages):
        raise ValueError('No readable text was found. A scanned PDF may need OCR.')
    return Resume(name, pages)


def read_document(name, data, ocr=False, ocr_language='eng'):
    if PurePosixPath(name.lower()).suffix == '.pdf':
        return read_pdf(name, data, ocr, ocr_language)
    if not ocr:
        raise ValueError('Enable OCR to read JPG resumes.')
    if len(data) > MAX_PDF_BYTES:
        raise ValueError('Image exceeds 10 MB.')
    from PIL import Image, ImageOps
    import pytesseract

    with Image.open(BytesIO(data), formats=['JPEG']) as image:
        if image.width * image.height > 25_000_000:
            raise ValueError('Image exceeds the OCR pixel limit.')
        text = pytesseract.image_to_string(ImageOps.exif_transpose(image), lang=ocr_language, timeout=30)
    if not text.strip():
        raise ValueError('OCR found no readable text in this image.')
    return Resume(name, (text,))


def read_upload(name, data, ocr=False, ocr_language='eng'):
    resumes, errors = [], []

    if ocr:
        import shutil

        if shutil.which('tesseract') is None:
            return [], [(name, 'OCR needs the Tesseract executable on PATH. Turn off OCR to extract PDF text only.')]

    def append_document(label, load_bytes):
        try:
            resumes.append(read_document(label, load_bytes(), ocr, ocr_language))
        except ImportError:
            raise
        except Exception as error:
            detail = str(error) if type(error) is ValueError else 'Document could not be read.'
            errors.append((label, detail))

    if len(data) > MAX_BATCH_BYTES:
        return [], [(name, 'Upload exceeds 50 MB.')]
    if PurePosixPath(name.lower()).suffix in DOCUMENT_SUFFIXES:
        append_document(name, lambda: data)
        return resumes, errors
    if not name.lower().endswith('.zip'):
        return [], [(name, 'Upload a PDF, JPG or ZIP archive.')]

    try:
        with ZipFile(BytesIO(data)) as archive:
            documents = [entry for entry in archive.infolist() if not entry.is_dir()
                         and PurePosixPath(entry.filename.lower()).suffix in DOCUMENT_SUFFIXES]
            if not documents:
                return [], [(name, 'Archive contains no PDFs or JPGs.')]
            if len(documents) > MAX_PDFS or sum(entry.file_size for entry in documents) > MAX_BATCH_BYTES:
                return [], [(name, 'Archive exceeds 100 documents or 50 MB of document data.')]
            for entry in documents:
                label = str(PurePosixPath(entry.filename.replace('\\', '/')))
                if entry.file_size > MAX_PDF_BYTES:
                    errors.append((label, 'Document exceeds 10 MB.'))
                    continue
                def load_entry():
                    with archive.open(entry) as stream:
                        return stream.read(MAX_PDF_BYTES + 1)

                append_document(label, load_entry)
    except BadZipFile:
        errors.append((name, 'ZIP could not be read.'))
    return resumes, errors
