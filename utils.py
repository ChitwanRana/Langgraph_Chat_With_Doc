import fitz
import pytesseract
from pdf2image import convert_from_path
from langchain_community.document_loaders import PyMuPDFLoader
import os

def extract_text_from_pdf(pdf_path):
    """Extracts text from normal or scanned PDFs using OCR."""
    text = ""
    try:
        # Try extracting text directly
        loader = PyMuPDFLoader(pdf_path)
        docs = loader.load()
        for doc in docs:
            text += doc.page_content
        if len(text.strip()) < 100:  # probably scanned PDF
            raise ValueError("Low text content, fallback to OCR")
    except:
        # Use OCR for scanned PDFs
        images = convert_from_path(pdf_path)
        for img in images:
            text += pytesseract.image_to_string(img)
    return text
