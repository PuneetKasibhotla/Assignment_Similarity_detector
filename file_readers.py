"""Turn a submission into text before comparing it with the rest of the class."""

from io import BytesIO
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

from pypdf import PdfReader

SUPPORTED_FORMATS = {".txt", ".pdf", ".docx"}


class UnreadableSubmission(ValueError):
    """A reason a teacher can act on."""


def pdf_text(data):
    reader = PdfReader(BytesIO(data))
    if reader.is_encrypted:
        raise UnreadableSubmission("Encrypted PDF. Export an unlocked copy.")
    pages = [(page.extract_text() or "").strip() for page in reader.pages]
    if not any(pages):
        raise UnreadableSubmission("No readable text in PDF. For scans, run OCR and upload again.")
    missing = pages.count("")
    note = f"{missing} of {len(pages)} pages contained no extractable text." if missing else ""
    return "\n\n".join(pages), note


def word_text(data):
    # Word stores paragraphs and table cells in reading order in the body XML.
    with ZipFile(BytesIO(data)) as archive:
        part = archive.getinfo("word/document.xml")
        if part.file_size > 16 * 1024 * 1024:
            raise UnreadableSubmission("Word document text is too large to process.")
        root = ElementTree.fromstring(archive.read(part))
    namespace = root.tag.partition("}")[0] + "}"
    body = root.find(f"{namespace}body")
    if body is None:
        raise UnreadableSubmission("Word document has no readable body.")
    text = []
    for element in body.iter():
        if element.tag == namespace + "p":
            text.append("\n\n")
        elif element.tag == namespace + "t":
            text.append(element.text or "")
        elif element.tag in (namespace + "br", namespace + "cr", namespace + "tab"):
            text.append("\t" if element.tag == namespace + "tab" else "\n")
    result = "".join(text).strip()
    if not result:
        raise UnreadableSubmission("No readable text in Word document. Check for image-only content.")
    return result


def read_submission(name, data):
    suffix = Path(name).suffix.lower()
    if suffix not in SUPPORTED_FORMATS:
        return {"name": name, "error": "Unsupported format"}
    note = ""
    try:
        if suffix == ".pdf":
            text, note = pdf_text(data)
        elif suffix == ".docx":
            text = word_text(data)
        else:
            text = data.decode("utf-8-sig")
            if "\x00" in text:
                raise UnreadableSubmission("Unreadable text encoding")
    except UnreadableSubmission as exc:
        return {"name": name, "error": str(exc)}
    except UnicodeDecodeError:
        if suffix == ".txt":
            return {"name": name, "error": "Could not read as UTF-8 text"}
        return {"name": name, "error": f"Could not decode {suffix} document. Export a fresh copy."}
    except Exception:
        # PDF and ZIP/XML parsers can raise several exceptions on damaged files.
        # Catch at the individual file boundary so other submissions still run.
        return {"name": name, "error": f"Could not read {suffix} file. Check the format or export a fresh copy."}
    return {"name": name, "text": text, "note": note}
