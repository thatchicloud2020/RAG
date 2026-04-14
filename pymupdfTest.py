import fitz  # PyMuPDF
import os
from PIL import Image
import pytesseract
import pandas as pd
import json

# -----------------------------
# CONFIG
# -----------------------------
PDF_PATH = "C:/Users/Shankar/ai-agent-project/resources/rag_test_document.pdf"
OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# -----------------------------
# HELPER FUNCTIONS
# -----------------------------

def extract_text(page, page_num):
    text = page.get_text()
    if text.strip():
        return [{
            "type": "text",
            "page": page_num,
            "content": text
        }]
    print(f"Extracted {len(text)} pages Text from PDF.")
    print(text[0] if text else "No text extracted.")  # Print the text of the first page for verification
    return []


def extract_images(doc, page, page_num):
    results = []
    images = page.get_images(full=True)

    for idx, img in enumerate(images):
        xref = img[0]
        base_image = doc.extract_image(xref)
        image_bytes = base_image["image"]
        ext = base_image["ext"]

        img_path = os.path.join(OUTPUT_DIR, f"page{page_num}_img{idx}.{ext}")

        with open(img_path, "wb") as f:
            f.write(image_bytes)

        # OCR
        try:
            image = Image.open(img_path)
            ocr_text = pytesseract.image_to_string(image)
        except Exception:
            ocr_text = ""

        results.append({
            "type": "image",
            "page": page_num,
            "file": img_path,
            "content": ocr_text.strip()
        })

    return results


def table_to_text(df):
    """Convert DataFrame to readable sentences"""
    sentences = []
    for _, row in df.iterrows():
        row_text = ", ".join([f"{col} is {row[col]}" for col in df.columns])
        sentences.append(row_text)
    return " ".join(sentences)


def extract_tables(page, page_num):
    results = []
    try:
        tables = page.find_tables()
    except Exception:
        tables = []

    for idx, table in enumerate(tables):
        try:
            df = table.to_pandas()

            results.append({
                "type": "table",
                "page": page_num,
                "content": table_to_text(df),
                "raw": df.to_dict()
            })
        except Exception:
            continue

    return results


# -----------------------------
# MAIN PIPELINE
# -----------------------------

def process_pdf(pdf_path):
    doc = fitz.open(pdf_path)
    documents = []

    for page_num, page in enumerate(doc):

        # TEXT
        documents.extend(extract_text(page, page_num))

        # IMAGES
        documents.extend(extract_images(doc, page, page_num))

        # TABLES
        documents.extend(extract_tables(page, page_num))

    doc.close()
    return documents


# -----------------------------
# RUN
# -----------------------------

if __name__ == "__main__":
    docs = process_pdf(PDF_PATH)

    # Save output
    with open("rag_documents.json", "w") as f:
        json.dump(docs, f, indent=2)

    print(f"✅ Extracted {len(docs)} elements")

    # Preview
    for d in docs[:5]:
        print("\n---")
        print(f"Type: {d['type']} | Page: {d['page']}")
        print(d["content"][:300])