"""Flask OCR application — extracts Japanese order form data using ."""

import io
import json
import os
import re
import time

from flask import Flask, jsonify, render_template, request
from google import genai
from google.genai import types
from PIL import Image
from werkzeug.utils import secure_filename

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 20 * 1024 * 1024  # 20 MB

ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "gif", "webp", "pdf"}

MIME_MAP = {
    "jpg":  "image/jpeg",
    "jpeg": "image/jpeg",
    "png":  "image/png",
    "gif":  "image/gif",
    "webp": "image/webp",
    "pdf":  "application/pdf",
}

EXTRACTION_PROMPT = """You are an expert OCR system specializing in Japanese order forms.
Carefully extract all structured data from this Japanese order form image.

The form contains:
- Header fields: 依頼日 (Request Date), 納品日 (Delivery Date)
- A table with columns:
  - 商品コード (Product Code)
  - 納品先コード (Delivery Destination Code)
  - 納品先名 (Delivery Destination Name)
  - 部所コード (Department Code)
  - 商品名 (Product Name)
  - 数量 (Quantity) — may be HANDWRITTEN

INSTRUCTIONS:
1. Read ALL text carefully, including handwritten numbers in the 数量 column.
2. If a field is blank or unreadable, use null.
3. Extract EVERY row, including partially filled ones.
4. Preserve original date format (e.g., 2026年3月18日).
5. Output exact kanji/kana characters as they appear.

Return ONLY a valid JSON object (no markdown, no explanation):
{
  "request_date": "<依頼日 value or null>",
  "delivery_date": "<納品日 value or null>",
  "items": [
    {
      "product_code": "<商品コード or null>",
      "delivery_destination_code": "<納品先コード or null>",
      "delivery_destination_name": "<納品先名 or null>",
      "department_code": "<部所コード or null>",
      "product_name": "<商品名 or null>",
      "quantity": "<数量 value or null>"
    }
  ]
}"""


def allowed_file(filename: str) -> bool:
    """Return True if the file extension is in the allowed set."""
    return (
        "." in filename
        and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def get_ext(filename: str) -> str:
    """Return the lowercase file extension without the dot."""
    return filename.rsplit(".", 1)[1].lower()


def parse_json_response(raw: str) -> dict:
    """Strip markdown fences and parse JSON from model response."""
    cleaned = re.sub(r"^```(?:json)?\s*", "", raw.strip())
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    return json.loads(cleaned)


def normalise(result: dict) -> dict:
    """Ensure result has expected keys and normalised items list."""
    result.setdefault("request_date", None)
    result.setdefault("delivery_date", None)
    items = result.get("items") if isinstance(result.get("items"), list) else []
    result["items"] = [
        {
            "product_code":              item.get("product_code"),
            "delivery_destination_code": item.get("delivery_destination_code"),
            "delivery_destination_name": item.get("delivery_destination_name"),
            "department_code":           item.get("department_code"),
            "product_name":              item.get("product_name"),
            "quantity":                  item.get("quantity"),
        }
        for item in items if isinstance(item, dict)
    ]
    return result


def run_ocr(file_bytes: bytes, filename: str) -> dict:
    """Run OCR using  and return a result dict."""
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        return {"error": "GEMINI_API_KEY is not set"}

    client = genai.Client(api_key=api_key)
    ext = get_ext(filename)

    if ext == "pdf":
        media_part = types.Part.from_bytes(data=file_bytes, mime_type="application/pdf")
    else:
        img = Image.open(io.BytesIO(file_bytes)).convert("RGB")
        buf = io.BytesIO()
        img.save(buf, format="JPEG")
        media_part = types.Part.from_bytes(data=buf.getvalue(), mime_type="image/jpeg")

    try:
        t0 = time.time()
        response = client.models.generate_content(
            model="gemini-3-flash-preview",
            contents=[media_part, EXTRACTION_PROMPT],
        )
        elapsed = round(time.time() - t0, 2)
    except Exception as e:  # noqa: BLE001
        err = str(e)
        if "API_KEY_INVALID" in err or "API key not valid" in err:
            return {"error": "Invalid GEMINI_API_KEY — check your key"}
        if "RESOURCE_EXHAUSTED" in err or "429" in err or "quota" in err.lower():
            return {"error": "Rate limit hit — wait 60s and retry"}
        return {"error": f" error: {err}"}

    raw = (response.text or "").strip()
    if not raw:
        return {"error": " returned empty response"}

    try:
        result = parse_json_response(raw)
    except json.JSONDecodeError as e:
        return {"error": f"JSON parse error: {e}", "raw_response": raw}

    return {"data": normalise(result), "elapsed_sec": elapsed, "model": "gemini-3-flash-preview"}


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
        return jsonify({"error": "Unsupported file type"}), 400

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
