from fastapi import FastAPI, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from backend.db import log_api_classification_event
from backend.service import predict_message

app = FastAPI(title="Email Spam Detection API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


class PredictRequest(BaseModel):
    message: str | None = Field(default=None, description="Email body text")
    text: str | None = Field(default=None, description="Alias for message")
    sender_id: str = Field(default="", description="Optional sender id")
    transactional_mode: bool = Field(default=True)
    spam_threshold: float = Field(default=0.80, ge=0.0, le=1.0)
    review_threshold: float = Field(default=0.60, ge=0.0, le=1.0)
    use_india_allowlist: bool = Field(default=True)
    custom_allowlist_domains_csv: str = Field(default="")
    use_sender_allowlist: bool = Field(default=True)
    custom_sender_allowlist_csv: str = Field(default="")


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/predict", responses={400: {"description": "message is required"}})
def predict(payload: PredictRequest, request: Request) -> dict:
    message_text = (payload.message or payload.text or "").strip()
    if not message_text:
        raise HTTPException(status_code=400, detail="message is required")

    result = predict_message(
        message_text=message_text,
        sender_id=payload.sender_id,
        transactional_mode=payload.transactional_mode,
        spam_threshold=payload.spam_threshold,
        review_threshold=payload.review_threshold,
        use_india_allowlist=payload.use_india_allowlist,
        custom_allowlist_domains_csv=payload.custom_allowlist_domains_csv,
        use_sender_allowlist=payload.use_sender_allowlist,
        custom_sender_allowlist_csv=payload.custom_sender_allowlist_csv,
    )

    logged, log_error = log_api_classification_event(
        message_text=message_text,
        sender_id=payload.sender_id,
        prediction=result,
        client_ip=request.client.host if request.client else None,
        user_agent=request.headers.get("user-agent"),
    )

    result["db_logged"] = logged
    if not logged and log_error:
        result["db_log_error"] = log_error

    return result
