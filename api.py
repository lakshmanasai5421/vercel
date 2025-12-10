# api_gateway_server.py
from flask import Flask, request, render_template, redirect, url_for, flash
import requests
import base64
import os

app = Flask(__name__)
app.secret_key = "gateway_secret_demo"

MAIN_HOST = "http://127.0.0.1:5000"
LOGIN_URL = f"{MAIN_HOST}/login"
PREDICT_URL = f"{MAIN_HOST}/predict"

LOGIN_CREDENTIALS = {
    "username": "123",
    "password": "123"
}

@app.route("/")
def home():
    return render_template("upload.html")

@app.route("/call_predict", methods=["POST"])
def call_predict():
    incoming_file = request.files.get("file")
    if incoming_file is None or incoming_file.filename == "":
        flash("Please upload a CSV file.", "danger")
        return redirect(url_for("home"))

    with requests.Session() as s:
        # 1) Login
        try:
            login_res = s.post(LOGIN_URL, data=LOGIN_CREDENTIALS, timeout=10)
        except requests.RequestException as e:
            return f"Error connecting to main server for login: {e}", 502

        if login_res.status_code not in (200, 302):
            app.logger.warning("Login returned status %s", login_res.status_code)

        # 2) Forward file to /predict (use bytes so we can base64 encode later)
        files = {"file": (incoming_file.filename, incoming_file.stream, "text/csv")}
        try:
            predict_res = s.post(PREDICT_URL, files=files, timeout=120, allow_redirects=True)
        except requests.RequestException as e:
            return f"Error forwarding file to main server: {e}", 502

        content_type = predict_res.headers.get("Content-Type", "")
        app.logger.info("Main server status=%s content-type=%s length=%d",
                        predict_res.status_code, content_type, len(predict_res.content or b""))

        # 3) base64 encode the raw bytes of the response and pass to template
        b64 = base64.b64encode(predict_res.content or b"").decode("utf-8")

        return render_template("result.html",
                               b64_content=b64,
                               status_code=predict_res.status_code,
                               content_type=content_type)

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5001, debug=True)
