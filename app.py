"""Flask OCR app — offline Japanese form extraction using PaddleOCR."""

import io
import os

import fitz  # pymupdf
import joblib
import numpy as np
from flask import Flask, jsonify, render_template, request
from paddleocr import PaddleOCR
from PIL import Image
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "pdf"}

# Initialise PaddleOCR once at startup.
# - Mobile det/rec models use ~400 MB vs ~2 GB for server models.
# - Document orientation/unwarping disabled — not needed for flat form scans.
os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
_ocr = PaddleOCR(
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    use_textline_orientation=False,
    text_detection_model_name="PP-OCRv5_mobile_det",
    text_recognition_model_name="PP-OCRv5_mobile_rec",
)

# Load the Japanese handwritten digit classifier (trained on 13,500 images, 0-9).
_clf_path = os.path.join(os.path.dirname(__file__), "digit_classifier.pkl")
_digit_clf = joblib.load(_clf_path) if os.path.exists(_clf_path) else None


def allowed_file(filename: str) -> bool:
    """Return True if file extension is supported."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def get_ext(filename: str) -> str:
    """Return lowercase extension without dot."""
    return filename.rsplit(".", 1)[1].lower()


def pdf_to_image(file_bytes: bytes) -> np.ndarray:
    """Convert first page of PDF to a numpy RGB image at 300 DPI."""
    doc = fitz.open(stream=file_bytes, filetype="pdf")
    page = doc[0]
    mat = fitz.Matrix(300 / 72, 300 / 72)  # 300 DPI — better handwriting recognition
    pix = page.get_pixmap(matrix=mat, colorspace=fitz.csRGB)
    img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
    return np.array(img)


def image_bytes_to_array(file_bytes: bytes) -> np.ndarray:
    """Convert uploaded image bytes to numpy RGB array."""
    img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
    return np.array(img)


def midpoint(box):
    """Return (cx, cy) centre of a PaddleOCR bounding box."""
    xs = [p[0] for p in box]
    ys = [p[1] for p in box]
    return (sum(xs) / 4, sum(ys) / 4)


def box_right(box):
    """Return right-most x of bounding box."""
    return max(p[0] for p in box)


def box_left(box):
    """Return left-most x of bounding box."""
    return min(p[0] for p in box)


def box_top(box):
    """Return top-most y of bounding box."""
    return min(p[1] for p in box)


def box_bottom(box):
    """Return bottom-most y of bounding box."""
    return max(p[1] for p in box)


def find_value_right(items, keyword, y_tol=30, max_cx=None):
    """
    Collect ALL text to the RIGHT of a keyword label on approximately the same row.
    Concatenates multiple boxes (handles handwritten dates split across boxes).
    max_cx: optional upper x bound to avoid crossing into the next field.
    """
    kw_lower = keyword.lower().replace(" ", "")
    anchor = None
    for box, text, _ in items:
        t = text.lower().replace(" ", "")
        if kw_lower in t:
            anchor = box
            break
    if anchor is None:
        return None

    cx_anchor, cy_anchor = midpoint(anchor)
    candidates = []
    for box, text, _ in items:
        cx, cy = midpoint(box)
        if abs(cy - cy_anchor) < y_tol and cx > cx_anchor + 5:
            if max_cx is None or cx < max_cx:
                candidates.append((cx, text.strip()))

    if not candidates:
        return None
    candidates.sort(key=lambda x: x[0])
    return " ".join(t for _, t in candidates if t) or None


import re as _re

def _fix_year(text: str) -> str:
    """
    Normalise a Japanese date string extracted from a handwritten form.
    - Removes OCR-inserted spaces around 年/月/日
    - Replaces common single-char misreads before 月 (e.g. '了'→'3')
    - Reconstructs truncated 4-digit years (e.g. '26年'→'2026年')
    - Strips stray tokens after 日 (e.g. trailing '1' from a nearby text box)
    """
    if not text:
        return text

    # Remove spaces inserted by OCR around date punctuation
    text = _re.sub(r'\s*(年|月|日)\s*', r'\1', text)

    # Fix common single-char OCR misreads that appear before 月
    # '了' looks like '3' in some handwriting styles
    MONTH_FIXES = {"了": "3", "一": "1", "二": "2", "三": "3", "六": "6", "七": "7"}
    for bad, good in MONTH_FIXES.items():
        text = text.replace(bad + "月", good + "月")

    # Reconstruct truncated year
    def _repair(m):
        yr = m.group(1)
        if len(yr) >= 4:
            return yr + "年"
        padded = "2026"[:4 - len(yr)] + yr
        if 2000 <= int(padded) <= 2099:
            return padded + "年"
        return "2026年"

    text = _re.sub(r'(\d{1,4})年', _repair, text)

    # Extract clean date pattern and normalise — discard trailing noise
    # Matches: YYYY年M月DD日 or YYYY年M月DD or YYYY年M月日 etc.
    m = _re.search(r'(\d{4}年\d{1,2}月)(\d{1,2})?(日)?', text)
    if m:
        result = m.group(1)                          # YYYY年M月
        if m.group(2):
            result += m.group(2)                     # DD
            result += m.group(3) if m.group(3) else "日"  # ensure 日 suffix
        return result
    return text


def extract_header(items):
    """Extract form header fields using keyword proximity."""
    def label_cx(kw):
        kw = kw.replace(" ", "")
        for box, text, _ in items:
            if kw in text.replace(" ", ""):
                return midpoint(box)[0]
        return None

    def find(kw, tol=35, max_cx=None):
        return find_value_right(items, kw, y_tol=tol, max_cx=max_cx)

    # Use 納品日 label x as right boundary for 依頼日 so they don't bleed into each other
    nouhin_cx = label_cx("納品日")

    request_date  = _fix_year(find("依頼日",    tol=40, max_cx=nouhin_cx))
    delivery_date = _fix_year(find("納品日",    tol=40))
    customer_code = find("得意先コード", tol=35)
    customer_name = find("顧客名",    tol=35)
    fax_number    = find("FAX番号",   tol=35)
    order_person  = find("発注担当者", tol=35)

    return {
        "customer_code": customer_code,
        "customer_name": customer_name,
        "order_person":  order_person,
        "fax_number":    fax_number,
        "request_date":  request_date,
        "delivery_date": delivery_date,
    }


def _classify_quantity_box(img_array: np.ndarray, box):
    """
    Crop the detected box from the image, split into digit strips if wide,
    and classify each digit using the custom handwritten-digit model.
    Returns a digit string (e.g. "7", "11") or None on failure.
    """
    if _digit_clf is None:
        return None

    xs = [int(p[0]) for p in box]
    ys = [int(p[1]) for p in box]
    x1, x2 = max(0, min(xs)), min(img_array.shape[1], max(xs))
    y1, y2 = max(0, min(ys)), min(img_array.shape[0], max(ys))
    if x2 <= x1 or y2 <= y1:
        return None

    crop = Image.fromarray(img_array).convert("L").crop((x1, y1, x2, y2))
    w, h = crop.size
    if w == 0 or h == 0:
        return None

    aspect = w / h

    def classify_strip(pil_img):
        arr = np.array(pil_img.resize((28, 28)), dtype=np.float32)
        # Training images: white digit on black background.
        # Form crops: black ink on white background → invert.
        arr = 255.0 - arr
        px = arr.flatten() / 255.0
        return str(_digit_clf.predict([px])[0])

    if aspect > 1.5:
        # Clearly multi-digit (e.g. "17" written with clear separation)
        n = max(2, round(aspect))
        sw = w // n
        return "".join(classify_strip(crop.crop((i * sw, 0, (i + 1) * sw, h))) for i in range(n))

    if aspect < 0.5:
        # Vertically stacked digits (e.g. "13" written with 1 on top, 3 below)
        mid = h // 2
        return classify_strip(crop.crop((0, 0, w, mid))) + classify_strip(crop.crop((0, mid, w, h)))

    return classify_strip(crop)


def find_table_header_y(items):
    """
    Find the y-coordinate of the table column header row
    (the row containing 商品コード and 商品名).
    Returns bottom-y of that row.
    """
    for box, text, _ in items:
        t = text.replace(" ", "")
        if "商品コード" in t or "商品名" in t:
            return box_bottom(box)
    return None


def build_col_ranges(items, img_width):
    """
    Detect column x-ranges by locating the header labels (数量, 商品名, 部所コード).
    Falls back to fixed percentages if labels are not found.
    """
    def find_cx(kw):
        kw = kw.replace(" ", "")
        for box, text, _ in items:
            if kw in text.replace(" ", ""):
                return midpoint(box)[0]
        return None

    qty_cx  = find_cx("数量")
    name_cx = find_cx("商品名")
    dept_cx = find_cx("部所コード")

    w = img_width
    if qty_cx and name_cx and dept_cx:
        # name_qty: midpoint between 商品名 and 数量 headers
        name_qty  = (name_cx + qty_cx) / 2
        # dept_name: 30% of gap from dept to name — keeps short product names
        # (whose center sits close to the column left edge) in product_name range
        dept_name = dept_cx + (name_cx - dept_cx) * 0.30
        # Left of dept_cx: split proportionally for the 3 left columns
        prod_end  = dept_cx * 0.38
        dc_end    = dept_cx * 0.58
        dn_end    = dept_cx * 0.85
        return {
            "product_code":               (0,          prod_end),
            "delivery_destination_code":  (prod_end,   dc_end),
            "delivery_destination_name":  (dc_end,     dn_end),
            "department_code":            (dn_end,     dept_name),
            "product_name":               (dept_name,  name_qty),
            "quantity":                   (name_qty,   w),
        }

    # Fallback to fixed percentages
    return {
        "product_code":               (0,      w * 0.17),
        "delivery_destination_code":  (w*0.17, w * 0.24),
        "delivery_destination_name":  (w*0.24, w * 0.32),
        "department_code":            (w*0.32, w * 0.44),
        "product_name":               (w*0.44, w * 0.84),
        "quantity":                   (w*0.84, w),
    }


def extract_table_rows(items, col_ranges, table_start_y, img_array=None):

    # Collect only items below the table header
    table_items = [
        (box, text, conf)
        for box, text, conf in items
        if box_top(box) > table_start_y
    ]

    if not table_items:
        return []

    # Cluster items into rows by y-coordinate.
    # Use 55px tolerance (row height ≈ 95px at 300 DPI) to capture handwritten
    # quantities that overflow slightly below the printed row boundary.
    table_items.sort(key=lambda x: box_top(x[0]))
    rows = []
    current_row = [table_items[0]]
    current_y = box_top(table_items[0][0])

    for item in table_items[1:]:
        y = box_top(item[0])
        if y - current_y < 55:
            current_row.append(item)
        else:
            rows.append(current_row)
            current_row = [item]
            current_y = y
    rows.append(current_row)

    result = []
    for row_items in rows:
        # Skip rows that have no useful content
        texts = [t.strip() for _, t, _ in row_items if t.strip()]
        if not texts:
            continue

        row = {k: None for k in col_ranges}

        for box, text, _ in row_items:
            cx = midpoint(box)[0]
            text = text.strip()
            if not text:
                continue
            for col, (x_min, x_max) in col_ranges.items():
                if x_min <= cx < x_max:
                    if col == "quantity" and img_array is not None and not text.isdigit():
                        # PaddleOCR gave a non-digit (e.g. 'X', '/', '之') —
                        # fall back to our trained digit classifier
                        clf_result = _classify_quantity_box(img_array, box)
                        cell_text = clf_result if clf_result is not None else text
                    else:
                        cell_text = text
                    if row[col] is None:
                        row[col] = cell_text
                    else:
                        row[col] += " " + cell_text
                    break

        # Skip completely empty rows
        if all(v is None for v in row.values()):
            continue
        # Skip rows that have no product_code AND no product_name (noise/border artefacts)
        if not row.get("product_code") and not row.get("product_name"):
            continue

        # Strip whitespace from quantity (classifier or OCR handles the actual value)
        if row.get("quantity"):
            row["quantity"] = row["quantity"].strip()

        result.append(row)

    return result


def run_ocr(file_bytes: bytes, filename: str) -> dict:
    """Run PaddleOCR on the uploaded file and parse the form."""
    ext = get_ext(filename)

    try:
        if ext == "pdf":
            img_array = pdf_to_image(file_bytes)
        else:
            img_array = image_bytes_to_array(file_bytes)
    except Exception as e:
        return {"error": f"Could not read file: {e}"}

    try:
        ocr_result = _ocr.ocr(img_array)
    except Exception as e:
        return {"error": f"PaddleOCR failed: {e}"}

    if not ocr_result or not ocr_result[0].get("rec_texts"):
        return {"error": "OCR returned no results — check image quality"}

    img_width = img_array.shape[1]

    # PaddleOCR 3.x returns OCRResult objects with rec_polys/rec_texts/rec_scores
    res = ocr_result[0]
    items = list(zip(res["rec_polys"], res["rec_texts"], res["rec_scores"]))

    header = extract_header(items)
    table_start_y = find_table_header_y(items)
    col_ranges = build_col_ranges(items, img_width)
    rows = extract_table_rows(items, col_ranges, table_start_y, img_array) if table_start_y else []

    return {"header": header, "items": rows}


# ─── Routes ────────────────────────────────────────────────────────────────────

@app.route("/")
def index():
    """Serve the main page."""
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    """Run OCR and return extracted data."""
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400

    file = request.files["file"]
    if not file.filename:
        return jsonify({"error": "No file selected"}), 400

    filename = secure_filename(file.filename)
    if not allowed_file(filename):
        return jsonify({"error": "Unsupported file type. Use PNG/JPG/WEBP/PDF"}), 400

    file_bytes = file.read()
    if not file_bytes:
        return jsonify({"error": "File is empty"}), 400

    result = run_ocr(file_bytes, filename)
    if "error" in result:
        return jsonify(result), 502

    return jsonify(result)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    app.run(debug=True, host="0.0.0.0", port=port)
