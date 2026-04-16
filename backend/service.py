from functools import lru_cache
from typing import Any

from transformers import pipeline

from app import (
    ALLOWLIST_SENDER_IDS,
    INDIA_COMMON_ALLOWLIST_DOMAINS,
    MODEL_ID,
    analyze_rule_signals,
    calibrate_spam_probability,
    decide_label,
    extract_domains,
    get_spam_probability,
    parse_csv_domains,
    parse_csv_sender_ids,
    preprocess_text,
)


@lru_cache(maxsize=1)
def load_classifier():
    return pipeline("text-classification", model=MODEL_ID, tokenizer=MODEL_ID)


def predict_message(
    message_text: str,
    sender_id: str = "",
    transactional_mode: bool = True,
    spam_threshold: float = 0.80,
    review_threshold: float = 0.60,
    use_india_allowlist: bool = True,
    custom_allowlist_domains_csv: str = "",
    use_sender_allowlist: bool = True,
    custom_sender_allowlist_csv: str = "",
) -> dict[str, Any]:
    classifier = load_classifier()
    prepared_text = preprocess_text(message_text)
    base_spam_prob, model_prediction, prob_map = get_spam_probability(classifier, prepared_text)

    custom_allowlist_domains = parse_csv_domains(custom_allowlist_domains_csv)
    effective_allowlist = set(custom_allowlist_domains)
    if use_india_allowlist:
        effective_allowlist.update(INDIA_COMMON_ALLOWLIST_DOMAINS)

    custom_sender_allowlist = parse_csv_sender_ids(custom_sender_allowlist_csv)
    effective_sender_allowlist = set(custom_sender_allowlist)
    if use_sender_allowlist:
        effective_sender_allowlist.update(ALLOWLIST_SENDER_IDS)

    signals = analyze_rule_signals(
        message_text,
        extract_domains(message_text),
        effective_allowlist,
        sender_id,
        effective_sender_allowlist,
    )

    if transactional_mode:
        calibrated_spam_prob, calibration_reasons = calibrate_spam_probability(base_spam_prob, signals)
        final_label = decide_label(calibrated_spam_prob, signals, spam_threshold, review_threshold)
    else:
        calibrated_spam_prob = base_spam_prob
        calibration_reasons = []
        if calibrated_spam_prob >= spam_threshold:
            final_label = "SPAM"
        elif calibrated_spam_prob >= review_threshold:
            final_label = "REVIEW"
        else:
            final_label = "HAM"

    model_confidence = float(prob_map.get("CONFIDENCE", 0.0))

    return {
        "spam": final_label == "SPAM",
        "label": final_label,
        "score": calibrated_spam_prob,
        "base_spam_probability": base_spam_prob,
        "model_prediction": model_prediction,
        "model_confidence": model_confidence,
        "calibration_reasons": calibration_reasons,
        "signals": signals,
        "probabilities": {
            "spam": prob_map["SPAM"],
            "ham": prob_map["HAM"],
        },
    }
