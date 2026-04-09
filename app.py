from flask import Flask, render_template, request, jsonify
from chatbot import chat

app = Flask(__name__)

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/get", methods=["POST"])
def get_bot_response():
    user_text = request.json.get("msg")
    if not user_text:
        return jsonify({"response": "I didn't hear anything... 😅"})
    
    # Use your existing chat logic
    bot_response = chat(user_text)
    
    # Format line breaks for HTML
    formatted_response = bot_response.replace("\n", "<br>")
    
    return jsonify({"response": formatted_response})

if __name__ == "__main__":
    app.run(debug=True, port=5000)
