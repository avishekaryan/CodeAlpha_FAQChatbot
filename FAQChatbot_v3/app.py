"""Flask app: chat UI + JSON API.   python app.py -> http://127.0.0.1:5001"""
import os

from flask import Flask, jsonify, request, send_from_directory

from chatbot import ChatBot

BASE = os.path.dirname(os.path.abspath(__file__))


def create_app(bot=None):
    app = Flask(__name__, static_folder="static", static_url_path="/static")
    bot = bot or ChatBot(db_path=os.path.join(BASE, "chat.db"))

    def err(msg, code):
        return jsonify({"error": msg}), code

    @app.get("/")
    def index():
        return send_from_directory(app.static_folder, "index.html")

    @app.post("/api/chat")
    def chat():
        data = request.get_json(silent=True) or {}
        try:
            return jsonify(bot.reply(data.get("message"), str(data.get("session", "anon"))[:64]))
        except ValueError as e:
            return err(str(e), 400)

    @app.get("/api/faqs")
    def faqs():
        return jsonify(bot.categories())

    @app.post("/api/feedback")
    def feedback():
        data = request.get_json(silent=True) or {}
        try:
            bot.feedback(int(data.get("id", 0)), data.get("helpful"))
        except (KeyError, ValueError, TypeError):
            return err("Invalid feedback.", 400)
        return jsonify({"ok": True})

    @app.get("/api/stats")
    def stats():
        return jsonify(bot.stats())

    @app.post("/api/admin/faq")
    def admin_add():
        token = os.getenv("ADMIN_TOKEN", "")
        if not token or request.headers.get("X-Admin-Token") != token:
            return err("Forbidden.", 403)
        d = request.get_json(silent=True) or {}
        try:
            new_id = bot.add_faq(d.get("category", ""), d.get("question", ""), d.get("answer", ""), d.get("variants", []))
        except ValueError as e:
            return err(str(e), 400)
        return jsonify({"id": new_id}), 201

    return app


if __name__ == "__main__":
    create_app().run(host="127.0.0.1", port=int(os.getenv("PORT", 5001)))
