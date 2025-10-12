from flask import Flask, render_template, request, jsonify, session
from utils import extract_text_from_pdf
from graph import build_vectorstore, build_graph
import os
from dotenv import load_dotenv

load_dotenv()

app = Flask(__name__)
app.secret_key = "supersecretkey"
app.config["UPLOAD_FOLDER"] = "uploads"

if not os.path.exists("uploads"):
    os.makedirs("uploads")

# Store chat history in session
@app.route("/")
def index():
    return render_template("index.html")

@app.route("/upload", methods=["POST"])
def upload_pdf():
    files = request.files.getlist("pdfs")
    text_data = ""
    for file in files:
        filepath = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
        file.save(filepath)
        text_data += extract_text_from_pdf(filepath)
    build_vectorstore(text_data)
    return render_template("chat.html", message="PDFs uploaded and processed successfully!")

@app.route("/chat", methods=["POST"])
def chat():
    user_input = request.json.get("message")
    if "history" not in session:
        session["history"] = []
    chain = build_graph()
    history = session["history"]
    result = chain.invoke({"question": user_input, "chat_history": history})
    session["history"].append((user_input, result["answer"]))
    return jsonify({"answer": result["answer"]})

if __name__ == "__main__":
    app.run(debug=True)
