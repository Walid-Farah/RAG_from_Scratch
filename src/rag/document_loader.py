from pypdf import PdfReader
from pathlib import Path


# 1 load document
def load_txt(path):
    return Path(path).read_text(encoding="utf-8")

def load_pdf(path):
    reader = PdfReader(path)

    text = ""

    for page in reader.pages:
        page_text = page.extract_text()

        if page_text:
            text += page_text + "\n"

    return text


def load_document(path):
    path = Path(path)

    if path.suffix.lower() == ".txt":
        return load_txt(path)

    elif path.suffix.lower() == ".pdf":
        return load_pdf(path)

    else:
        raise ValueError(
            f"Format non supporté : {path.suffix}"
        )