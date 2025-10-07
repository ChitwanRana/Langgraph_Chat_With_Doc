from flask import Flask, render_template, request, jsonify
from graph import build_graph, update_chat_history, load_memory

app = Flask(__name__)
graph = None

@app.route("/", methods=["GET", "POST"])
def index():
    global graph
    if request.method == "POST":
        pdf = request.files["pdf"]
        path = f"data/uploads/{pdf.filename}"
        pdf.save(path)
        graph = build_graph(path)
        return render_template("chat.html", uploaded=True, chat_history=load_memory())
    return render_template("chat.html", uploaded=False, chat_history=load_memory())

@app.route("/chat", methods=["POST"])
def chat():
    global graph
    user_input = request.json["message"]
    if not graph:
        return jsonify({"response": "Please upload a PDF first."})
    state = {"user_input": user_input}
    response = graph.invoke(state)
    bot_reply = response["response"]
    update_chat_history(user_input, bot_reply)
    return jsonify({"response": bot_reply})

if __name__ == "__main__":
    app.run(debug=True)
