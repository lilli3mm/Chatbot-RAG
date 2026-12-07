import os
import socket
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS
from rag_engine import ask_physics_bot

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

app = Flask(__name__, static_folder=BASE_DIR)
CORS(app, resources={r"/*": {"origins": "*"}})


def get_lan_ip() -> str:
  try:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.connect(("8.8.8.8", 80))
    ip = s.getsockname()[0]
    s.close()
    return ip
  except Exception:
    return "127.0.0.1"


@app.route("/")
def serve_index():
  return send_from_directory(BASE_DIR, "index.html")


@app.route("/manifest.json")
def serve_manifest():
  return send_from_directory(
      BASE_DIR, "manifest.json", mimetype="application/manifest+json"
  )


@app.route("/sw.js")
def serve_sw():
  return send_from_directory(
      BASE_DIR, "sw.js", mimetype="application/javascript"
  )


@app.route("/api/health", methods=["GET"])
def health_check():
  has_key = bool(os.getenv("GEMINI_API_KEY", "").strip())
  return jsonify({
      "status": "ok",
      "has_server_key": has_key,
  })


@app.route("/api/chat", methods=["POST"])
def chat_endpoint():
  data = request.get_json(silent=True) or {}
  result = ask_physics_bot(
      user_query=data.get("query", ""),
      grade=data.get("grade", "Tất cả"),
      api_key=data.get("api_key", ""),
      user_images_b64=data.get("images", []),
      history=data.get("history", []),
      mode=data.get("mode", "chat"),
      student_profile=data.get("student_profile", {}),
  )
  return jsonify(result)


if __name__ == "__main__":
  port = int(os.environ.get("PORT", 5000))
  lan_ip = get_lan_ip()
  print("\n========================================================")
  print(f"  Web tren may tinh : http://127.0.0.1:{port}")
  print(f"  Mo tren Android   : http://{lan_ip}:{port}")
  print("========================================================\n")
  app.run(host="0.0.0.0", port=port, debug=True)