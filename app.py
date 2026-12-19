
from flask import (
    Flask, render_template, request,
    redirect, url_for, send_file, flash
)

import tensorflow as tf
import numpy as np
import sqlite3
import json
import os
import base64

from PIL import Image
from io import BytesIO
from datetime import datetime
from werkzeug.utils import secure_filename

from tensorflow.keras.applications.vgg16 import preprocess_input

from reportlab.lib.pagesizes import A4
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer,
    Table, TableStyle, Image as PDFImage
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch


# ==========================================
# FLASK CONFIGURATION
# ==========================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__)

app.secret_key = "dermaai_project_secret"

app.config["MAX_CONTENT_LENGTH"] = 5 * 1024 * 1024

DB_NAME = os.path.join(BASE_DIR, "dermaai_history.db")

MODEL_PATH = os.path.join(
    BASE_DIR, "skin_disease_vgg16.keras"
)

UPLOAD_FOLDER = os.path.join(
    BASE_DIR, "static", "uploads"
)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png"}


# ==========================================
# CLASS NAMES
# ==========================================

CLASS_NAMES = [
    "Actinic Keratoses (AKIEC)",
    "Basal Cell Carcinoma (BCC)",
    "Benign Keratosis (BKL)",
    "Dermatofibroma (DF)",
    "Melanoma (MEL)",
    "Melanocytic Nevi (NV)",
    "Vascular Lesions (VASC)"
]

CLASS_CODES = [
    "AKIEC", "BCC", "BKL", "DF",
    "MEL", "NV", "VASC"
]


DISEASE_INFO = {
    "AKIEC": "Actinic keratoses and related skin lesions.",
    "BCC": "Basal cell carcinoma is a type of skin cancer.",
    "BKL": "Benign keratosis-like skin lesions.",
    "DF": "Dermatofibroma is generally a benign fibrous skin growth.",
    "MEL": "Melanoma is a potentially serious type of skin cancer.",
    "NV": "Melanocytic nevi are commonly known as moles.",
    "VASC": "Vascular lesions involve blood vessels."
}


DISCLAIMER = (
    "Educational demonstration only. This model output is not "
    "a medical diagnosis or a reliable assessment of cancer risk. "
    "Consult a qualified dermatologist."
)


# ==========================================
# LOAD VGG16 MODEL
# ==========================================

model = None


def load_model():

    global model

    if model is None:

        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(
                f"Model file not found: {MODEL_PATH}"
            )

        model = tf.keras.models.load_model(
            MODEL_PATH,
            compile=False
        )

    return model


# ==========================================
# DATABASE
# ==========================================

def init_database():

    conn = sqlite3.connect(DB_NAME)

    conn.execute("""
        CREATE TABLE IF NOT EXISTS prediction_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            filename TEXT,
            predicted_class TEXT,
            model_score REAL,
            predictions TEXT,
            image BLOB,
            created_at TEXT
        )
    """)

    conn.commit()
    conn.close()


def save_prediction(
    filename,
    predicted_class,
    model_score,
    predictions,
    image_bytes
):

    conn = sqlite3.connect(DB_NAME)

    conn.execute("""
        INSERT INTO prediction_history
        (
            filename,
            predicted_class,
            model_score,
            predictions,
            image,
            created_at
        )
        VALUES (?, ?, ?, ?, ?, ?)
    """, (
        filename,
        predicted_class,
        model_score,
        json.dumps([float(x) for x in predictions]),
        image_bytes,
        datetime.now().strftime("%d-%m-%Y %I:%M:%S %p")
    ))

    conn.commit()
    conn.close()


def get_history():

    conn = sqlite3.connect(DB_NAME)

    conn.row_factory = sqlite3.Row

    records = conn.execute("""
        SELECT *
        FROM prediction_history
        ORDER BY id DESC
    """).fetchall()

    conn.close()

    return records


def delete_record(record_id):

    conn = sqlite3.connect(DB_NAME)

    conn.execute(
        "DELETE FROM prediction_history WHERE id = ?",
        (record_id,)
    )

    conn.commit()
    conn.close()


def clear_history():

    conn = sqlite3.connect(DB_NAME)

    conn.execute(
        "DELETE FROM prediction_history"
    )

    conn.commit()
    conn.close()


init_database()


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def allowed_file(filename):

    return (
        "." in filename and
        filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS
    )


def image_to_base64(image_bytes):

    return base64.b64encode(
        image_bytes
    ).decode("utf-8")


def get_prediction_details(predictions):

    results = []

    for i, code in enumerate(CLASS_CODES):

        results.append({
            "name": CLASS_NAMES[i],
            "code": code,
            "score": round(float(predictions[i]) * 100, 2),
            "info": DISEASE_INFO[code]
        })

    return sorted(
        results,
        key=lambda x: x["score"],
        reverse=True
    )


# ==========================================
# PDF REPORT
# ==========================================

def generate_pdf_report(record):

    buffer = BytesIO()

    doc = SimpleDocTemplate(
        buffer,
        pagesize=A4,
        rightMargin=40,
        leftMargin=40,
        topMargin=40,
        bottomMargin=40
    )

    styles = getSampleStyleSheet()

    elements = []

    elements.append(
        Paragraph(
            "DermaAI - Skin Classification Report",
            styles["Title"]
        )
    )

    elements.append(Spacer(1, 15))

    elements.append(
        Paragraph(
            "Academic VGG16 Deep Learning Project",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 15))

    elements.append(
        Paragraph(
            f"<b>Date:</b> {record['created_at']}",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"<b>Image:</b> {record['filename']}",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 15))

    if record["image"]:

        image_buffer = BytesIO(record["image"])

        uploaded_image = Image.open(
            image_buffer
        ).convert("RGB")

        image_buffer = BytesIO()

        uploaded_image.thumbnail((500, 400))

        uploaded_image.save(
            image_buffer,
            format="JPEG"
        )

        image_buffer.seek(0)

        elements.append(
            PDFImage(
                image_buffer,
                width=2.5 * inch,
                height=2.5 * inch,
                kind="proportional"
            )
        )

        elements.append(Spacer(1, 15))

    elements.append(
        Paragraph(
            "Top Prediction",
            styles["Heading2"]
        )
    )

    elements.append(
        Paragraph(
            f"<b>{record['predicted_class']}</b>",
            styles["Normal"]
        )
    )

    elements.append(
        Paragraph(
            f"Model score: {record['model_score']:.2f}%",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 15))

    elements.append(
        Paragraph(
            "All Category Scores",
            styles["Heading2"]
        )
    )

    predictions = json.loads(
        record["predictions"]
    )

    table_data = [
        ["Disease Category", "Model Score"]
    ]

    for i, name in enumerate(CLASS_NAMES):

        table_data.append([
            name,
            f"{float(predictions[i]) * 100:.2f}%"
        ])

    table = Table(
        table_data,
        colWidths=[350, 120]
    )

    table.setStyle(TableStyle([

        ("BACKGROUND", (0, 0), (-1, 0),
         colors.HexColor("#49377A")),

        ("TEXTCOLOR", (0, 0), (-1, 0),
         colors.white),

        ("GRID", (0, 0), (-1, -1), 0.5,
         colors.grey),

        ("PADDING", (0, 0), (-1, -1), 8),

        ("VALIGN", (0, 0), (-1, -1), "MIDDLE")

    ]))

    elements.append(table)

    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            f"<b>Disclaimer:</b> {DISCLAIMER}",
            styles["Normal"]
        )
    )

    doc.build(elements)

    buffer.seek(0)

    return buffer


# ==========================================
# HOME PAGE
# ==========================================

@app.route("/")
def home():

    return render_template("index.html")


# ==========================================
# PREDICTION ROUTE
# ==========================================

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:

        flash("Please upload an image.")

        return redirect(url_for("home"))

    file = request.files["image"]

    if file.filename == "":

        flash("Please select an image.")

        return redirect(url_for("home"))

    if not allowed_file(file.filename):

        flash("Only JPG, JPEG and PNG files are allowed.")

        return redirect(url_for("home"))

    try:

        image_bytes = file.read()

        image = Image.open(
            BytesIO(image_bytes)
        ).convert("RGB")

        resized_image = image.resize((224, 224))

        image_array = np.array(
            resized_image,
            dtype=np.float32
        )

        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        image_array = preprocess_input(
            image_array
        )

        trained_model = load_model()

        predictions = trained_model.predict(
            image_array,
            verbose=0
        )[0]

        if len(predictions) != len(CLASS_NAMES):

            raise ValueError(
                "Model output does not match seven categories."
            )

        predicted_index = int(
            np.argmax(predictions)
        )

        predicted_class = CLASS_NAMES[
            predicted_index
        ]

        model_score = float(
            predictions[predicted_index] * 100
        )

        short_code = CLASS_CODES[
            predicted_index
        ]

        disease_info = DISEASE_INFO[
            short_code
        ]

        filename = secure_filename(
            file.filename
        )

        save_prediction(
            filename,
            predicted_class,
            model_score,
            predictions,
            image_bytes
        )

        results = get_prediction_details(
            predictions
        )

        image_data = image_to_base64(
            image_bytes
        )

        return render_template(
            "result.html",
            filename=filename,
            predicted_class=predicted_class,
            model_score=model_score,
            disease_info=disease_info,
            results=results,
            image_data=image_data,
            disclaimer=DISCLAIMER
        )

    except Exception as error:

        app.logger.exception(
            "Prediction failed"
        )

        flash(
            f"Unable to process image: {error}"
        )

        return redirect(url_for("home"))


# ==========================================
# DASHBOARD
# ==========================================

@app.route("/dashboard")
def dashboard():

    records = get_history()

    total_images = len(records)

    category_counts = {
        name: 0 for name in CLASS_NAMES
    }

    for record in records:

        if record["predicted_class"] in category_counts:

            category_counts[
                record["predicted_class"]
            ] += 1

    unique_categories = sum(
        1 for count in category_counts.values()
        if count > 0
    )

    return render_template(
        "dashboard.html",
        records=records,
        total_images=total_images,
        category_counts=category_counts,
        unique_categories=unique_categories
    )


# ==========================================
# PREDICTION HISTORY
# ==========================================

@app.route("/history")
def history():

    records = get_history()

    return render_template(
        "history.html",
        records=records
    )


# ==========================================
# DOWNLOAD PDF
# ==========================================

@app.route("/download/<int:record_id>")
def download_pdf(record_id):

    conn = sqlite3.connect(DB_NAME)

    conn.row_factory = sqlite3.Row

    record = conn.execute(
        "SELECT * FROM prediction_history WHERE id = ?",
        (record_id,)
    ).fetchone()

    conn.close()

    if record is None:

        return "Record not found", 404

    pdf = generate_pdf_report(record)

    return send_file(
        pdf,
        as_attachment=True,
        download_name=f"DermaAI_Report_{record_id}.pdf",
        mimetype="application/pdf"
    )


# ==========================================
# DELETE HISTORY
# ==========================================

@app.route("/delete/<int:record_id>", methods=["POST"])
def delete_history_record(record_id):

    delete_record(record_id)

    flash("Prediction record deleted.")

    return redirect(url_for("history"))


@app.route("/clear-history", methods=["POST"])
def delete_all_history():

    clear_history()

    flash("All prediction history deleted.")

    return redirect(url_for("history"))


# ==========================================
# ERROR HANDLERS
# ==========================================

@app.errorhandler(413)
def file_too_large(error):

    flash("Image size must be less than 5 MB.")

    return redirect(url_for("home"))


# ==========================================
# RUN FLASK APPLICATION
# ==========================================

if __name__ == "__main__":

    app.run(
        host="127.0.0.1",
        port=8502,
        debug=True,
        use_reloader=False
    )
