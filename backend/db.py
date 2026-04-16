import os
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path
from typing import Any

from pymongo import MongoClient


def _load_mongo_uri() -> str | None:
    env_uri = os.getenv("MONGO_URI")
    if env_uri:
        return env_uri

    secrets_path = Path(__file__).resolve().parents[1] / ".streamlit" / "secrets.toml"
    if not secrets_path.exists():
        return None

    try:
        import tomllib

        with secrets_path.open("rb") as f:
            secrets = tomllib.load(f)
        return secrets.get("MONGO_URI")
    except Exception:
        return None


@lru_cache(maxsize=1)
def get_mongo_client() -> MongoClient | None:
    mongo_uri = _load_mongo_uri()
    if not mongo_uri:
        return None

    try:
        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
        client.admin.command("ping")
        return client
    except Exception:
        return None


def log_api_classification_event(
    message_text: str,
    sender_id: str,
    prediction: dict[str, Any],
    client_ip: str | None,
    user_agent: str | None,
) -> tuple[bool, str | None]:
    client = get_mongo_client()
    if client is None:
        return False, "MongoDB logging is disabled because MONGO_URI is missing or invalid."

    document = {
        "message_text": message_text,
        "model_prediction": prediction.get("model_prediction"),
        "final_label": prediction.get("label"),
        "base_spam_probability": prediction.get("base_spam_probability"),
        "calibrated_spam_probability": prediction.get("score"),
        "model_confidence": prediction.get("model_confidence"),
        "sender_id": sender_id,
        "calibration_reasons": prediction.get("calibration_reasons", []),
        "signals": prediction.get("signals", {}),
        "source": "extension_api",
        "request_meta": {
            "client_ip": client_ip,
            "user_agent": user_agent,
        },
        "created_at": datetime.now(timezone.utc),
    }

    try:
        db = client["hackathon_db"]
        db["spam_logs"].insert_one(document)
        return True, None
    except Exception as exc:
        return False, f"Failed to write API prediction to MongoDB: {exc}"
