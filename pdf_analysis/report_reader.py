import pdfplumber

def read_pdf(path):

    pages_text = []

    with pdfplumber.open(path) as pdf:

        for i, page in enumerate(pdf.pages):

            page_text = page.extract_text()

            if page_text:
                pages_text.append(f"--- Page {i+1} ---\n{page_text}")

    return "\n".join(pages_text)