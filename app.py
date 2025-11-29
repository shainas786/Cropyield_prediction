# app.py (Groq FREE WORKING VERSION - Updated Models)
import os
from flask import Flask, request, render_template, jsonify, session
from flask_session import Session
from datetime import datetime
from groq import Groq

# Load ML prediction function
from model_utils import predict_yield

# ---------------- CONFIG ----------------
app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["SESSION_TYPE"] = "filesystem"
app.config["SECRET_KEY"] = os.environ.get("FLASK_SECRET", "secret123")
Session(app)

# Groq Client
client = Groq(api_key=os.environ.get("GROQ_API_KEY"))

# ---------------- LLM FUNCTION ----------------
def call_llm(messages, model="llama-3.1-8b-instant"):
    """
    Uses the new Groq models (2025). Recommended model:
    - llama-3.1-8b-instant (fast, free)
    - llama-3.1-70b-versatile (more powerful)
    """
    try:
        response = client.chat.completions.create(
            model=model,
            messages=messages,
            max_tokens=300,
            temperature=0.3
        )
        return response.choices[0].message.content.strip()
    except Exception as e:
        return f"LLM error: {e}"


def init_chat():
    return [{
        "role": "system",
        "content": (
            "You are a helpful agricultural assistant. "
            "You can explain crop yield predictions, farming insights, and input preparation."
        )
    }]


@app.before_request
def setup_chat():
    if "chat_history" not in session:
        session["chat_history"] = init_chat()


# ---------------- ROUTES ----------------
@app.route("/")
def home():
    return render_template("index.html")


# ----- PREDICTION -----
@app.route("/predict", methods=["POST"])
def predict():
    data = request.form or request.json

    try:
        result = predict_yield(
            data.get("Year"),
            data.get("average_rain_fall_mm_per_year"),
            data.get("pesticides_tonnes"),
            data.get("avg_temp"),
            data.get("Area"),
            data.get("Item")
        )

        return jsonify({
            "prediction": result,
            "timestamp": datetime.utcnow().isoformat() + "Z"
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 400


# ----- CHAT -----
@app.route("/chat", methods=["POST"])
def chat():
    data = request.json
    user_msg = data.get("message", "").strip()

    if not user_msg:
        return jsonify({"reply": "Please type a message"}), 400

    chat_history = session["chat_history"]
    chat_history.append({"role": "user", "content": user_msg})

    # If prediction JSON provided
    if data.get("inputs"):
        inputs = data["inputs"]
        try:
            pred = predict_yield(
                inputs.get("Year"),
                inputs.get("average_rain_fall_mm_per_year"),
                inputs.get("pesticides_tonnes"),
                inputs.get("avg_temp"),
                inputs.get("Area"),
                inputs.get("Item")
            )
            reply = f"Predicted crop yield: {pred:.2f} hg/ha"
        except Exception as e:
            reply = f"Prediction error: {e}"

        chat_history.append({"role": "assistant", "content": reply})
        session["chat_history"] = chat_history
        return jsonify({"reply": reply})

    # Otherwise, call Groq LLM
    ai_reply = call_llm(chat_history)
    chat_history.append({"role": "assistant", "content": ai_reply})
    session["chat_history"] = chat_history

    return jsonify({"reply": ai_reply})


# Reset chat
@app.route("/reset_chat", methods=["POST"])
def reset_chat():
    session["chat_history"] = init_chat()
    return jsonify({"status": "ok"})


if __name__ == "__main__":
    app.run(debug=True, port=5000)
