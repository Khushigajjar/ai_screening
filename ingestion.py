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


def read_pdf(name, data, ocr=False):
    from pypdf import PdfReader

    if len(data) > MAX_PDF_BYTES:
        raise ValueError('PDF exceeds 10 MB.')
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise ValueError('PDF is password protected.')
    if len(reader.pages) > MAX_PAGES:
        raise ValueError('PDF exceeds 20 pages.')
    pages = tuple(page.extract_text() or '' for page in reader.pages)
    if ocr and any(not page.strip() for page in pages):
        import pypdfium2 as pdfium
        import pytesseract

        with pdfium.PdfDocument(data) as document:
            recovered = list(pages)
            for index, text in enumerate(pages):
                if not text.strip():
                    with closing(document[index]) as page:
                        if page.get_width() * page.get_height() > 2_000_000:
                            raise ValueError('Scanned page exceeds the OCR size limit.')
                        bitmap = page.render(scale=2)
                        try:
                            recovered[index] = pytesseract.image_to_string(bitmap.to_pil(), timeout=20)
                        finally:
                            bitmap.close()
            pages = tuple(recovered)
    if not any(page.strip() for page in pages):
        raise ValueError('No readable text was found. A scanned PDF may need OCR.')
    return Resume(name, pages)


def read_upload(name, data, ocr=False):
    resumes, errors = [], []

    if ocr:
        import shutil

        if shutil.which('tesseract') is None:
            return [], [(name, 'OCR needs the Tesseract executable on PATH. Turn off OCR to extract PDF text only.')]

    def append_pdf(label, load_bytes):
        try:
            resumes.append(read_pdf(label, load_bytes(), ocr=ocr))
        except ImportError:
            raise
        except Exception as error:
            detail = str(error) if type(error) is ValueError else 'PDF could not be read.'
            errors.append((label, detail))

    if len(data) > MAX_BATCH_BYTES:
        return [], [(name, 'Upload exceeds 50 MB.')]
    if name.lower().endswith('.pdf'):
        append_pdf(name, lambda: data)
        return resumes, errors
    if not name.lower().endswith('.zip'):
        return [], [(name, 'Upload a PDF or a ZIP archive.')]

    try:
        with ZipFile(BytesIO(data)) as archive:
            pdfs = [entry for entry in archive.infolist()
                    if not entry.is_dir() and entry.filename.lower().endswith('.pdf')]
            if not pdfs:
                return [], [(name, 'Archive contains no PDFs.')]
            if len(pdfs) > MAX_PDFS or sum(entry.file_size for entry in pdfs) > MAX_BATCH_BYTES:
                return [], [(name, 'Archive exceeds 100 PDFs or 50 MB of PDF data.')]
            for entry in pdfs:
                label = str(PurePosixPath(entry.filename.replace('\\', '/')))
                if entry.file_size > MAX_PDF_BYTES:
                    errors.append((label, 'PDF exceeds 10 MB.'))
                    continue
                def load_entry():
                    with archive.open(entry) as stream:
                        return stream.read(MAX_PDF_BYTES + 1)

                append_pdf(label, load_entry)
    except BadZipFile:
        errors.append((name, 'ZIP could not be read.'))
    return resumes, errors
