import re
from datetime import datetime, timezone
from urllib.parse import urlparse

import streamlit as st
from transformers import pipeline

from pymongo import MongoClient

# ==========================================
# 1. CLOUD COMPUTING: Secure MongoDB Connection
# ==========================================
@st.cache_resource
def init_connection():
    mongo_uri = st.secrets.get("MONGO_URI")
    if not mongo_uri:
        return None

    try:
        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=5000)
        client.admin.command("ping")
        return client
    except Exception:
        return None


def get_collection():
    client = init_connection()
    if client is None:
        return None
    db = client["hackathon_db"]
    return db["spam_logs"]

def get_users_collection():
    client = init_connection()
    if client is None:
        return None
    db = client["hackathon_db"]
    return db["users"]


def get_feedback_collection():
    client = init_connection()
    if client is None:
        return None
    db = client["hackathon_db"]
    return db["feedback_logs"]

def log_classification_event(
    message_text: str,
    model_prediction: str,
    final_label: str,
    base_spam_prob: float,
    calibrated_spam_prob: float,
    model_confidence: float,
    sender_id: str,
    signals: dict,
    calibration_reasons: list[str],
) -> tuple[bool, str | None]:
    collection = get_collection()
    if collection is None:
        return False, "MongoDB logging is disabled because MONGO_URI is missing or invalid."

    document = {
        "message_text": message_text,
        "model_prediction": model_prediction,
        "final_label": final_label,
        "base_spam_probability": base_spam_prob,
        "calibrated_spam_probability": calibrated_spam_prob,
        "model_confidence": model_confidence,
        "sender_id": sender_id,
        "calibration_reasons": calibration_reasons,
        "signals": signals,
        "created_at": datetime.now(timezone.utc),
    }

    try:
        collection.insert_one(document)
        return True, None
    except Exception as exc:
        return False, f"Failed to write to MongoDB: {exc}"


def log_not_spam_feedback(
    prediction_id: str,
    message_text: str,
    original_final_label: str,
    model_prediction: str,
    username: str | None,
) -> tuple[bool, str | None]:
    feedback_collection = get_feedback_collection()
    if feedback_collection is None:
        return False, "MongoDB feedback logging is disabled because MONGO_URI is missing or invalid."

    feedback_doc = {
        "prediction_id": prediction_id,
        "message_text": message_text,
        "feedback_action": "MARK_NOT_SPAM",
        "corrected_label": "HAM",
        "original_final_label": original_final_label,
        "model_prediction": model_prediction,
        "username": username,
        "created_at": datetime.now(timezone.utc),
    }

    try:
        feedback_collection.insert_one(feedback_doc)
        return True, None
    except Exception as exc:
        return False, f"Failed to save feedback to MongoDB: {exc}"


MODEL_ID = "roshana1s/spam-message-classifier"
LABEL_MAP = {
    "LABEL_0": "HAM",
    "LABEL_1": "SPAM",
}

TRANSACTIONAL_KEYWORDS = [
    "otp",
    "one-time password",
    "one time password",
    "verification code",
    "verification otp",
    "login code",
    "authenticator code",
    "password reset code",
    "security code",
    "passcode",
    "one-time code",
    "one time code",
    "order",
    "order id",
    "order number",
    "invoice",
    "receipt",
    "shipping",
    "shipped",
    "delivery",
    "out for delivery",
    "delivered",
    "dispatch",
    "dispatched",
    "track",
    "tracking",
    "awb",
    "waybill",
    "consignment",
    "arrive",
    "account alert",
    "transaction alert",
    "debit alert",
    "credit alert",
    "debited",
    "credited",
    "upi",
    "upi ref",
    "utr",
    "imps",
    "neft",
    "rtgs",
    "txn id",
    "transaction id",
    "mandate",
    "emi",
    "refund",
    "refund initiated",
    "refund processed",
    "delivery pin",
    "do not share",
    "booking confirmed",
    "pnr",
    "ticket confirmed",
    "bill payment",
    "recharge successful",
    "expires in",
    "valid for",
]

SECURITY_KEYWORDS = [
    "secure your account",
    "if you did not request",
    "if you didn't request",
    "if not done by you",
    "if not you",
    "unauthorized",
    "password reset",
    "login attempt",
    "sign-in attempt",
    "new device login",
    "two factor",
    "2fa",
    "verification",
    "verify it's you",
    "never share",
    "do not share this code",
    "fraud alert",
    "suspicious activity",
    "account recovery",
    "security alert",
    "temporary code",
    "one-time passcode",
    "account verification",
]

SPAMMY_KEYWORDS = [
    "free",
    "winner",
    "won",
    "claim now",
    "urgent action",
    "act now",
    "limited time",
    "click now",
    "guaranteed",
    "lottery",
    "congratulations",
    "cash prize",
    "gift card",
    "earn money",
    "double your money",
    "no investment",
    "work from home",
    "join whatsapp group",
    "join telegram",
    "crypto giveaway",
    "100% profit",
    "exclusive deal",
    "lowest price",
    "limited stock",
    "buy now",
    "discount code",
    "loan approved",
    "instant loan",
    "no cibil",
    "pre-approved loan",
    "guaranteed return",
    "risk free",
    "urgent response",
    "click link below",
    "act immediately",
    "share this message",
    "share this code",
]

URL_SHORTENER_DOMAINS = {
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "cutt.ly", "shorturl.at",
    "is.gd", "buff.ly", "rb.gy", "tiny.cc", "rebrand.ly", "lnkd.in", "adf.ly", "bit.do",
    "tiny.one", "short.io", "cutt.us", "v.gd", "soo.gd", "s.id", "shorte.st", "t.ly",
    "clck.ru", "mcaf.ee", "qr.ae", "ln.run",
}

SUSPICIOUS_TLDS = {
    ".xyz", ".top", ".click", ".work", ".cam", ".loan", ".kim", ".fit", ".win", ".country",
    ".gq", ".cf", ".tk", ".ml", ".ga", ".monster", ".rest", ".quest", ".buzz", ".zip",
    ".mov",
}

INDIA_COMMON_ALLOWLIST_DOMAINS = {
    # Banks and financial institutions
    "sbi.co.in", "onlinesbi.sbi", "hdfcbank.com", "icicibank.com", "axisbank.com", "kotak.com",
    "kotakbank.com", "pnbindia.in", "pnbibanking.in", "unionbankofindia.co.in", "canarabank.com",
    "bankofbaroda.in", "indianbank.in", "bankofindia.co.in", "centralbankofindia.co.in", "idbibank.in",
    "idfcfirstbank.com", "yesbank.in", "indusind.com", "federalbank.co.in", "bandhanbank.com",
    "rblbank.com", "southindianbank.com", "kvb.co.in", "csb.co.in", "dhanbank.com", "ucobank.com",
    "iob.in", "saraswatbank.com", "jkbank.com", "tmb.in", "hsbc.co.in", "sc.com", "dbs.com",
    "aubank.in", "equitasbank.com", "ujjivansfb.in", "janabank.com", "suryodaybank.com", "esafbank.com",
    "fincarebank.com",

    # Payments and fintech
    "paytm.com", "phonepe.com", "googlepay.com", "gpay.app", "bharatpe.com", "amazonpay.in",
    "mobikwik.com", "freecharge.in", "bhimupi.org.in", "npci.org.in", "razorpay.com", "payu.in",
    "cashfree.com", "ccavenue.com", "instamojo.com", "billdesk.com",

    # Online shopping and commerce
    "amazon.in", "flipkart.com", "myntra.com", "ajio.com", "tatacliq.com", "nykaa.com", "jiomart.com",
    "meesho.com", "snapdeal.com", "shopclues.com", "firstcry.com", "bigbasket.com", "blinkit.com",
    "zepto.co.in", "pharmeasy.in", "netmeds.com", "1mg.com",

    # Delivery and logistics
    "indiapost.gov.in", "dtdc.in", "bluedart.com", "delhivery.com", "ekartlogistics.com", "ecomexpress.in",
    "xpressbees.com", "shadowfax.in", "rivigo.com", "gati.com", "trackon.in", "professionalcouriers.com",
    "tcil.com", "safexpress.com", "mahindralogistics.com", "porter.in",

    # Travel and ticketing
    "irctc.co.in", "airindia.com", "goindigo.in", "akasaair.com", "spicejet.com", "makemytrip.com",
    "goibibo.com", "yatra.com", "redbus.in",

    # Government and identity services
    "uidai.gov.in", "digilocker.gov.in", "cowin.gov.in", "mygov.in", "incometax.gov.in", "gst.gov.in",
    "parivahan.gov.in", "passportindia.gov.in", "india.gov.in",

    # Telecom and consumer apps
    "jio.com", "airtel.in", "vi.in", "bsnl.co.in", "tataplay.com", "reliancedigital.in", "croma.com",
    "vijaysales.com", "swiggy.com", "zomato.com",

    # Additional BFSI and insurance
    "bankofmaharashtra.in", "karnatakabank.com", "cityunionbank.com", "punjabandsindbank.co.in",
    "suryodaybank.co.in", "esafsmallfinancebank.com", "fincarebank.in", "utkarsh.bank",
    "bajajfinserv.in", "hdbfs.com", "tatacapital.com", "adityabirlacapital.com", "ltfs.com",
    "mahindrafinance.com", "muthootfinance.com", "manappuram.com", "shriramfinance.in", "iifl.com",
    "piramalfinance.com", "licindia.in", "hdfclife.com", "sbilife.co.in", "iciciprulife.com",
    "maxlifeinsurance.com", "tataaia.com", "bajajallianz.com", "newindia.co.in", "uiic.co.in",
    "orientalinsurance.org.in", "nationalinsurance.nic.co.in", "starhealth.in", "careinsurance.com",
    "niva.co.in", "policybazaar.com", "paisabazaar.com", "acko.com",

    # Additional payments and commerce
    "payzapp.com", "cred.club", "credapp.in", "fampay.in", "pinepg.in", "open.money",
    "tataneu.com", "relianceretail.com", "decathlon.in", "shoppersstop.com", "lenskart.com",
    "pepperfry.com", "urbanladder.com", "naaptol.com", "homeshop18.com", "dmart.in",

    # Additional logistics and travel
    "shiprocket.in", "dotzot.in", "aramex.com", "fedex.com", "dhl.com", "ups.com",
    "bombinoexp.com", "trackyourcourier.com", "shreeanjanicourier.com", "stcourier.com",
    "madhurcouriers.in", "booking.com", "agoda.com", "cleartrip.com", "ixigo.com",
    "easemytrip.com", "airasia.co.in", "vistara.com",

    # Additional government and utility services
    "epfindia.gov.in", "umang.gov.in", "onlineservices.nsdl.com", "npscra.nsdl.co.in", "nsdl.co.in",
    "camsonline.com", "kfintech.com", "sebi.gov.in", "rbi.org.in", "mca.gov.in", "eci.gov.in",

    # Additional digital and consumer platforms
    "myjio.com", "viindia.com", "whatsapp.com", "telegram.org", "signal.org", "discord.com",
    "zoom.us", "microsoftonline.com", "okta.com", "adobe.com", "github.com", "olacabs.com",
    "uber.com", "rapido.bike", "dominos.co.in", "pizzahut.co.in", "mcdelivery.co.in",
    "apollo247.com", "practo.com",
}

ALLOWLIST_SENDER_IDS = {
    "SBIINB", "SBIOTP", "HDFCBK", "ICICIB", "AXISBK", "KOTAKB", "PNBSMS", "CANBNK", "BOBTXN",
    "IDFCFB", "YESBNK", "INDUSB", "RBLBNK", "AUBANK", "PAYTMB", "PHONEP", "AMZNIN", "FLPKRT",
    "MYNTRA", "AJIOIN", "JIOMRT", "BIGBKT", "BLINKT", "ZEPTOO", "DHLVRY", "BLUDRT", "DTDCCR",
    "INDPST", "EKARTL", "XPRESS", "SHDFAX", "IRCTCI", "AIRIND", "INDIGO", "REDBUS", "AIRTEL",
    "RELIAN", "VIIND", "BSNLIN", "SWIGGY", "ZOMATO", "PHRMES", "NETMED", "OTPALR", "PAYUIN",
    "RZRPAY", "CSHFRE", "CCAVEN", "INSTMJ", "BILLDK", "BHARPE", "MOBIKW", "FRCHRG", "CREDCL",
    "PAYZAP", "FAMPAY", "AMAZON", "AMZPAY", "NYKAAA", "MEESHO", "SHOPSY", "DECTHL", "LENSKT",
    "PEPFRY", "DMARTI", "SHIPRK", "ARAMEX", "FEDEXI", "DHLIND", "UPSIND", "ECOMEX", "BMBEXP",
    "MMTIND", "GOIBBO", "IXIGOO", "CLRTIP", "EASYMY", "SPCJET", "AKSAAI", "VISTRA", "UIDAII",
    "DGLOCK", "EPFOIN", "GSTNIN", "UMANGG", "NSDLIN", "CAMSON", "KFINTE", "RBIIND", "SEBIIN",
    "JIOINF", "WHATSB", "TELEGR", "SIGNAL", "DISCRD", "ZOOMIN", "MSFTOT", "OKTAIN", "GITHUB",
    "OLACAB", "UBERIN", "RAPIDO", "DOMINO", "PZAHUT", "MCDLRY", "LICIND", "SBILIF", "HDFCLF",
    "ICPRUL", "MAXLIF", "TATAAI", "BJAJAZ", "CAREIN", "NIVAHL", "BFLIND", "TATCAP", "HDBFIN",
    "MUTHOT", "MANAPP", "SHRRAM", "IIFLHL", "PIRAML", "PRCTOO", "APOLLO",
}

BRAND_KEYWORDS = {
    "amazon": ["amazon", "amazon pay"],
    "flipkart": ["flipkart"],
    "myntra": ["myntra"],
    "ajio": ["ajio"],
    "nykaa": ["nykaa"],
    "meesho": ["meesho"],
    "jiomart": ["jiomart"],
    "bigbasket": ["bigbasket"],
    "blinkit": ["blinkit"],
    "zepto": ["zepto"],
    "sbi": ["sbi", "state bank"],
    "hdfc": ["hdfc"],
    "hdfclife": ["hdfc life"],
    "icici": ["icici"],
    "icicipru": ["icici prudential", "icici pru"],
    "axis": ["axis bank", "axis"],
    "kotak": ["kotak"],
    "lic": ["lic"],
    "paytm": ["paytm"],
    "phonepe": ["phonepe"],
    "razorpay": ["razorpay"],
    "payu": ["payu"],
    "cashfree": ["cashfree"],
    "cred": ["cred"],
    "bharatpe": ["bharatpe"],
    "swiggy": ["swiggy"],
    "zomato": ["zomato"],
    "airtel": ["airtel"],
    "jio": ["jio"],
    "dtdc": ["dtdc"],
    "indiapost": ["india post", "indiapost"],
    "xpressbees": ["xpressbees"],
    "ecomexpress": ["ecom express", "ecomexpress"],
    "shiprocket": ["shiprocket"],
    "irctc": ["irctc"],
    "makemytrip": ["makemytrip"],
    "goibibo": ["goibibo"],
    "redbus": ["redbus"],
    "indigo": ["indigo"],
    "spicejet": ["spicejet"],
    "airindia": ["air india", "airindia"],
    "delhivery": ["delhivery"],
    "bluedart": ["blue dart", "bluedart"],
    "uidai": ["uidai", "aadhaar", "aadhar"],
    "digilocker": ["digilocker"],
    "epfo": ["epfo", "pf claim"],
}

BRAND_DOMAIN_MAP = {
    "amazon": {"amazon.in", "amazon.com", "amazonpay.in"},
    "flipkart": {"flipkart.com", "ekartlogistics.com"},
    "myntra": {"myntra.com"},
    "ajio": {"ajio.com"},
    "nykaa": {"nykaa.com"},
    "meesho": {"meesho.com"},
    "jiomart": {"jiomart.com"},
    "bigbasket": {"bigbasket.com"},
    "blinkit": {"blinkit.com"},
    "zepto": {"zepto.co.in"},
    "sbi": {"sbi.co.in", "onlinesbi.sbi"},
    "hdfc": {"hdfcbank.com"},
    "hdfclife": {"hdfclife.com"},
    "icici": {"icicibank.com"},
    "icicipru": {"iciciprulife.com"},
    "axis": {"axisbank.com"},
    "kotak": {"kotak.com", "kotakbank.com"},
    "lic": {"licindia.in"},
    "paytm": {"paytm.com"},
    "phonepe": {"phonepe.com"},
    "razorpay": {"razorpay.com"},
    "payu": {"payu.in"},
    "cashfree": {"cashfree.com"},
    "cred": {"cred.club", "credapp.in"},
    "bharatpe": {"bharatpe.com"},
    "swiggy": {"swiggy.com"},
    "zomato": {"zomato.com"},
    "airtel": {"airtel.in"},
    "jio": {"jio.com"},
    "dtdc": {"dtdc.in"},
    "indiapost": {"indiapost.gov.in"},
    "xpressbees": {"xpressbees.com"},
    "ecomexpress": {"ecomexpress.in"},
    "shiprocket": {"shiprocket.in"},
    "irctc": {"irctc.co.in"},
    "makemytrip": {"makemytrip.com"},
    "goibibo": {"goibibo.com"},
    "redbus": {"redbus.in"},
    "indigo": {"goindigo.in"},
    "spicejet": {"spicejet.com"},
    "airindia": {"airindia.com"},
    "delhivery": {"delhivery.com"},
    "bluedart": {"bluedart.com"},
    "uidai": {"uidai.gov.in"},
    "digilocker": {"digilocker.gov.in"},
    "epfo": {"epfindia.gov.in"},
}


@st.cache_resource
def load_classifier():
    # Cache the pipeline so the model is loaded only once per app session.
    return pipeline("text-classification", model=MODEL_ID, tokenizer=MODEL_ID)


def preprocess_text(text: str) -> str:
    # Mask URL patterns to reduce URL-only bias in older spam datasets.
    cleaned = re.sub(r"(https?://\S+|www\.\S+)", "<URL>", text)
    cleaned = re.sub(r"\s+", " ", cleaned)
    return cleaned.strip()


def extract_domains(text: str) -> list[str]:
    urls = re.findall(r"(?:https?://|www\.)\S+", text)

    # Also capture bare domains like example.com/reset that appear without a scheme.
    bare_domains = re.findall(r"\b(?:[a-zA-Z0-9-]+\.)+[a-zA-Z]{2,}(?:/[^\s]*)?", text)
    for item in bare_domains:
        lowered = item.lower()
        if lowered.startswith(("http://", "https://", "www.")):
            continue
        if "@" in lowered:
            continue
        urls.append(item)

    domains: list[str] = []
    for url in urls:
        cleaned_url = url.strip(".,);:!?")
        candidate = cleaned_url if cleaned_url.startswith("http") else f"http://{cleaned_url}"
        netloc = urlparse(candidate).netloc.lower().strip()
        netloc = netloc.split(":")[0]
        if netloc.startswith("www."):
            netloc = netloc[4:]
        if netloc:
            domains.append(netloc)
    return domains


def normalize_sender_id(sender_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9]", "", sender_id).upper()


def parse_csv_domains(csv_text: str) -> set[str]:
    return {item.strip().lower() for item in csv_text.split(",") if item.strip()}


def parse_csv_sender_ids(csv_text: str) -> set[str]:
    return {normalize_sender_id(item) for item in csv_text.split(",") if item.strip()}


def domain_is_allowlisted(domain: str, allowlisted_domains: set[str]) -> bool:
    return domain in allowlisted_domains or any(domain.endswith(f".{d}") for d in allowlisted_domains)


def find_brand_mentions(text: str) -> set[str]:
    found: set[str] = set()
    lowered = text.lower()
    for brand, keywords in BRAND_KEYWORDS.items():
        for keyword in keywords:
            if re.search(rf"\b{re.escape(keyword)}\b", lowered):
                found.add(brand)
                break
    return found


def analyze_rule_signals(
    original_text: str,
    domains: list[str],
    allowlisted_domains: set[str],
    sender_id: str,
    allowlisted_sender_ids: set[str],
) -> dict:
    lowered = original_text.lower()

    transactional_hits = [k for k in TRANSACTIONAL_KEYWORDS if k in lowered]
    security_hits = [k for k in SECURITY_KEYWORDS if k in lowered]
    spammy_hits = [k for k in SPAMMY_KEYWORDS if k in lowered]

    code_hits = re.findall(r"(?<!\d)\d{4,8}(?!\d)", original_text)
    has_expiry_hint = bool(re.search(r"\b(expire|expires|expiry|valid for|minutes?)\b", lowered))

    normalized_sender = normalize_sender_id(sender_id)
    sender_allowlisted = bool(normalized_sender and normalized_sender in allowlisted_sender_ids)

    allowlisted_domain_hits = [d for d in domains if domain_is_allowlisted(d, allowlisted_domains)]
    shortener_hits = [d for d in domains if domain_is_allowlisted(d, URL_SHORTENER_DOMAINS)]
    ip_hits = [d for d in domains if re.fullmatch(r"(?:\d{1,3}\.){3}\d{1,3}", d)]
    punycode_hits = [d for d in domains if "xn--" in d]
    suspicious_tld_hits = [
        d for d in domains if any(d.endswith(suffix) for suffix in SUSPICIOUS_TLDS)
    ]
    hyphenated_hits = [d for d in domains if d.count("-") >= 2]
    long_domain_hits = [d for d in domains if len(d) >= 35]

    brand_mentions = find_brand_mentions(original_text)
    brand_domain_mismatch = False
    if brand_mentions and domains:
        expected_domains: set[str] = set()
        for brand in brand_mentions:
            expected_domains.update(BRAND_DOMAIN_MAP.get(brand, set()))
        if expected_domains:
            brand_domain_mismatch = not any(
                domain_is_allowlisted(domain, expected_domains) for domain in domains
            )

    transactional_signal_score = len(transactional_hits) + len(security_hits)
    if code_hits:
        transactional_signal_score += 1
    if has_expiry_hint:
        transactional_signal_score += 1

    transactional_candidate = transactional_signal_score >= 2 and (bool(code_hits) or bool(transactional_hits))
    high_risk_signal = bool(
        shortener_hits
        or ip_hits
        or punycode_hits
        or suspicious_tld_hits
        or hyphenated_hits
        or long_domain_hits
        or brand_domain_mismatch
    )
    has_non_allowlisted_link = bool(domains and len(allowlisted_domain_hits) < len(domains))

    return {
        "transactional_hits": sorted(set(transactional_hits)),
        "security_hits": sorted(set(security_hits)),
        "spammy_hits": sorted(set(spammy_hits)),
        "code_hits": code_hits,
        "has_expiry_hint": has_expiry_hint,
        "sender_allowlisted": sender_allowlisted,
        "allowlisted_domain_hits": sorted(set(allowlisted_domain_hits)),
        "shortener_hits": sorted(set(shortener_hits)),
        "ip_hits": sorted(set(ip_hits)),
        "punycode_hits": sorted(set(punycode_hits)),
        "suspicious_tld_hits": sorted(set(suspicious_tld_hits)),
        "hyphenated_hits": sorted(set(hyphenated_hits)),
        "long_domain_hits": sorted(set(long_domain_hits)),
        "brand_mentions": sorted(set(brand_mentions)),
        "brand_domain_mismatch": brand_domain_mismatch,
        "domains": domains,
        "transactional_signal_score": transactional_signal_score,
        "transactional_candidate": transactional_candidate,
        "high_risk_signal": high_risk_signal,
        "has_non_allowlisted_link": has_non_allowlisted_link,
    }


def get_spam_probability(classifier, text: str) -> tuple[float, str, dict[str, float]]:
    # Request all class scores when available so we can calibrate consistently.
    results = classifier(text, truncation=True, top_k=None)
    if isinstance(results, list) and results and isinstance(results[0], list):
        results = results[0]

    scores: dict[str, float] = {}
    for item in results:
        raw = str(item.get("label", "UNKNOWN"))
        norm = LABEL_MAP.get(raw, raw).upper()
        scores[norm] = float(item.get("score", 0.0))

    spam_prob = scores.get("SPAM", 0.0)
    ham_prob = scores.get("HAM", 0.0)

    if spam_prob == 0.0 and ham_prob > 0.0:
        spam_prob = max(0.0, 1.0 - ham_prob)
    if ham_prob == 0.0 and spam_prob > 0.0:
        ham_prob = max(0.0, 1.0 - spam_prob)

    predicted = "SPAM" if spam_prob >= ham_prob else "HAM"
    confidence = max(spam_prob, ham_prob)
    return spam_prob, predicted, {"SPAM": spam_prob, "HAM": ham_prob, "CONFIDENCE": confidence}


def calibrate_spam_probability(
    base_spam_prob: float,
    signals: dict,
) -> tuple[float, list[str]]:
    adjusted = base_spam_prob
    reasons: list[str] = []

    spammy_count = len(signals["spammy_hits"])
    transactional_score = signals["transactional_signal_score"]

    if signals["transactional_candidate"]:
        if transactional_score >= 3 and spammy_count == 0:
            adjusted -= 0.30
            reasons.append("strong transactional or otp pattern")
        elif spammy_count <= 1:
            adjusted -= 0.18
            reasons.append("transactional pattern detected")

    if signals["allowlisted_domain_hits"]:
        adjusted -= 0.10
        reasons.append("allowlisted domain detected")
        if signals["transactional_candidate"]:
            adjusted -= 0.08
            reasons.append("allowlisted domain with transactional context")

    if signals["sender_allowlisted"]:
        adjusted -= 0.12
        reasons.append("allowlisted sender id")

    if signals["has_non_allowlisted_link"] and signals["transactional_candidate"]:
        adjusted += 0.05
        reasons.append("transactional text with non-allowlisted link")

    if spammy_count >= 2:
        adjusted += 0.12
        reasons.append("multiple promotional spam cues")
    if spammy_count >= 4:
        adjusted += 0.08
        reasons.append("heavy promotional language")

    if signals["shortener_hits"]:
        adjusted += 0.14
        reasons.append("url shortener detected")
    if signals["ip_hits"] or signals["punycode_hits"]:
        adjusted += 0.20
        reasons.append("obfuscated link pattern")
    if signals["suspicious_tld_hits"]:
        adjusted += 0.10
        reasons.append("suspicious link tld")
    if signals["hyphenated_hits"]:
        adjusted += 0.08
        reasons.append("highly hyphenated domain")
    if signals["long_domain_hits"]:
        adjusted += 0.08
        reasons.append("unusually long domain")
    if signals["brand_domain_mismatch"]:
        adjusted += 0.18
        reasons.append("brand and link domain mismatch")

    adjusted = min(1.0, max(0.0, adjusted))
    return adjusted, reasons


def decide_label(calibrated_spam_prob: float, signals: dict, spam_threshold: float, review_threshold: float) -> str:
    trusted_context = bool(
        signals["sender_allowlisted"] or signals["allowlisted_domain_hits"] or not signals["domains"]
    )

    if (
        signals["transactional_candidate"]
        and calibrated_spam_prob < spam_threshold
        and trusted_context
        and not signals["high_risk_signal"]
    ):
        return "TRANSACTIONAL"

    if calibrated_spam_prob >= spam_threshold:
        return "SPAM"

    if calibrated_spam_prob >= review_threshold or signals["high_risk_signal"]:
        return "REVIEW"

    return "HAM"


def format_items(items: list[str]) -> str:
    return ", ".join(items) if items else "none"


def main() -> None:
    st.set_page_config(page_title="Transactional Safe Spam Detector", page_icon="📧", layout="centered")

    # --- SESSION STATE INITIALIZATION ---
    if "request_count" not in st.session_state:
        st.session_state.request_count = 0
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
    if "username" not in st.session_state:
        st.session_state.username = None
    if "last_prediction" not in st.session_state:
        st.session_state.last_prediction = None
    if "submitted_feedback_ids" not in st.session_state:
        st.session_state.submitted_feedback_ids = []

    # --- CUSTOMER AUTHENTICATION UI ---
    with st.sidebar:
        st.header("👤 User Account")
        
        if st.session_state.logged_in:
            st.success(f"Welcome back, {st.session_state.username}!")
            st.write("✅ Unlimited Scans Unlocked")
            if st.button("Log Out"):
                st.session_state.logged_in = False
                st.session_state.username = None
                st.rerun()
        else:
            st.write("Guest Mode: Limit 5 scans.")
            auth_mode = st.radio("Account Options", ["Login", "Create Account"], horizontal=True)
            
            auth_user = st.text_input("Username")
            auth_pass = st.text_input("Password", type="password")
            
            if auth_mode == "Create Account":
                if st.button("Register"):
                    users_col = get_users_collection()
                    if users_col is not None:
                        # SWE/Security Check: Does user exist?
                        if users_col.find_one({"username": auth_user}):
                            st.error("Username already exists!")
                        else:
                            # Note for demo: In production, we would hash this password!
                            users_col.insert_one({"username": auth_user, "password": auth_pass})
                            st.success("Account created! You can now log in.")
            
            elif auth_mode == "Login":
                if st.button("Log In"):
                    users_col = get_users_collection()
                    if users_col is not None:
                        # Check DB for matching credentials
                        user = users_col.find_one({"username": auth_user, "password": auth_pass})
                        if user:
                            st.session_state.logged_in = True
                            st.session_state.username = auth_user
                            st.rerun()
                        else:
                            st.error("Invalid username or password.")
        st.divider()

    st.title("Transactional Safe Spam Detector")
    st.write("Classifies messages into TRANSACTIONAL, HAM, REVIEW, or SPAM using a single model with rule-based risk calibration.")
    st.caption(f"Model ID: {MODEL_ID}")

    # --- ADDITION 2: RATE LIMITER ---
    if "request_count" not in st.session_state:
        st.session_state.request_count = 0

    with st.expander("Advanced classification settings", expanded=False):
        transactional_mode = st.checkbox(
            "Enable transactional-safe rules (otp, sender/domain trust, brand-link checks)",
            value=True,
        )
        spam_threshold = st.slider(
            "Spam threshold",
            min_value=0.60,
            max_value=0.99,
            value=0.80,
            step=0.01,
        )
        review_threshold = st.slider(
            "Review threshold (messages between review and spam threshold are marked REVIEW)",
            min_value=0.30,
            max_value=0.95,
            value=0.60,
            step=0.01,
        )
        use_india_allowlist = st.checkbox(
            "Use built-in India transactional allowlist (about 100 common domains)",
            value=True,
        )
        custom_allowlist_domains_csv = st.text_input(
            "Custom allowlist domains (comma-separated)",
            value="amazon.com, paypal.com, google.com, microsoft.com, apple.com",
            help="Any matching link domain lowers spam risk, especially for otp and order messages.",
        )

        use_sender_allowlist = st.checkbox(
            "Use built-in sender id allowlist",
            value=True,
        )
        custom_sender_allowlist_csv = st.text_input(
            "Custom sender ids (comma-separated)",
            value="",
            help="Example sender ids: HDFCBK, SBIINB, AMZNIN",
        )
        sender_id = st.text_input(
            "Sender ID in message metadata (optional)",
            value="",
            help="If provided and allowlisted, spam risk is lowered.",
        )

        active_allowlist_size = len(INDIA_COMMON_ALLOWLIST_DOMAINS) if use_india_allowlist else 0
        st.caption(f"Built-in India allowlist domains active: {active_allowlist_size}")
        active_sender_allowlist_size = len(ALLOWLIST_SENDER_IDS) if use_sender_allowlist else 0
        st.caption(f"Built-in sender ids active: {active_sender_allowlist_size}")

    if review_threshold >= spam_threshold:
        st.warning("Review threshold must be lower than spam threshold.")
        return

    user_input = st.text_area(
        "Message text",
        height=180,
        placeholder="Example: Congratulations! You won a free iPhone. Click this link now...",
    )

    if st.button("Classify", type="primary"):
        if not user_input.strip():
            st.warning("Please enter some text first.")
            return

        # --- THE RATE LIMITER LOGIC ---
        if not st.session_state.logged_in and st.session_state.request_count >= 5:
            st.error("🚨 Guest Rate Limit Exceeded (5/5). Please create an account in the sidebar to continue scanning.")
            return
            
        st.session_state.request_count += 1
        # ------------------------------
        if not user_input.strip():
            st.warning("Please enter some text first.")
            return

        with st.spinner("Loading model and running inference..."):
            classifier = load_classifier()
            prepared_text = preprocess_text(user_input)
            base_spam_prob, model_pred, prob_map = get_spam_probability(classifier, prepared_text)

        custom_allowlist_domains = parse_csv_domains(custom_allowlist_domains_csv)
        effective_allowlist = set(custom_allowlist_domains)
        if use_india_allowlist:
            effective_allowlist.update(INDIA_COMMON_ALLOWLIST_DOMAINS)

        custom_sender_allowlist = parse_csv_sender_ids(custom_sender_allowlist_csv)
        effective_sender_allowlist = set(custom_sender_allowlist)
        if use_sender_allowlist:
            effective_sender_allowlist.update(ALLOWLIST_SENDER_IDS)

        signals = analyze_rule_signals(
            user_input,
            extract_domains(user_input),
            effective_allowlist,
            sender_id,
            effective_sender_allowlist,
        )

        if transactional_mode:
            calibrated_prob, calibration_reasons = calibrate_spam_probability(base_spam_prob, signals)
            final_label = decide_label(calibrated_prob, signals, spam_threshold, review_threshold)
        else:
            calibrated_prob = base_spam_prob
            calibration_reasons = []
            if calibrated_prob >= spam_threshold:
                final_label = "SPAM"
            elif calibrated_prob >= review_threshold:
                final_label = "REVIEW"
            else:
                final_label = "HAM"

        model_conf = float(prob_map.get("CONFIDENCE", 0.0))

        st.subheader("Threat Analysis Meter")
        
        # --- CUSTOM UI: DYNAMIC CONFIDENCE METER ---
        # Determine the color based on the final label
        if final_label == "SPAM":
            bar_color = "#ff4b4b" # Red
        elif final_label == "REVIEW":
            bar_color = "#ffa421" # Yellow/Orange
        else:
            bar_color = "#00c04b" # Green
            
        percent = int(calibrated_prob * 100)
        
        # Inject custom HTML/CSS for a sleek progress bar
        st.markdown(f"""
        <div style="background-color: #333333; border-radius: 10px; height: 25px; width: 100%; margin-bottom: 20px; box-shadow: inset 0 1px 3px rgba(0,0,0,0.5);">
            <div style="background-color: {bar_color}; width: {percent}%; height: 100%; border-radius: 10px; transition: width 0.8s ease-in-out; text-align: center; color: white; font-weight: bold; line-height: 25px; font-size: 14px;">
                {percent}% Risk
            </div>
        </div>
        """, unsafe_allow_html=True)
        # -------------------------------------------

        st.write(f"**Final Decision:** {final_label}")
        if final_label != "SPAM":
            st.caption(f"Raw AI Prediction: {model_pred} ({model_conf:.2%} confidence before our security rules applied)")
        st.caption(
            f"Class probabilities - SPAM: {prob_map['SPAM']:.2%}, HAM: {prob_map['HAM']:.2%}"
        )

        if calibration_reasons:
            st.info("Calibration applied: " + "; ".join(calibration_reasons))

        st.subheader("Rule Signals")
        st.write(f"Transactional signal score: **{signals['transactional_signal_score']}**")
        st.caption(f"Transactional keywords: {format_items(signals['transactional_hits'])}")
        st.caption(f"Security keywords: {format_items(signals['security_hits'])}")
        st.caption(f"Spammy keywords: {format_items(signals['spammy_hits'])}")
        st.caption(f"Allowlisted domains matched: {format_items(signals['allowlisted_domain_hits'])}")
        st.caption(f"Mentioned brands: {format_items(signals['brand_mentions'])}")
        if signals["brand_domain_mismatch"]:
            st.warning("Brand-domain mismatch detected: brand mentioned in text but link domain does not match known domains.")
        if signals["shortener_hits"]:
            st.warning(f"URL shorteners detected: {format_items(signals['shortener_hits'])}")
        if signals["ip_hits"] or signals["punycode_hits"] or signals["suspicious_tld_hits"]:
            st.warning(
                "Suspicious URL pattern detected: "
                f"ip={format_items(signals['ip_hits'])}, "
                f"punycode={format_items(signals['punycode_hits'])}, "
                f"tld={format_items(signals['suspicious_tld_hits'])}"
            )
        if signals["hyphenated_hits"] or signals["long_domain_hits"]:
            st.warning(
                "Potentially obfuscated domain detected: "
                f"hyphenated={format_items(signals['hyphenated_hits'])}, "
                f"long={format_items(signals['long_domain_hits'])}"
            )

        if final_label == "SPAM":
            st.error("This looks like spam.")
        elif final_label == "REVIEW":
            st.warning("This message should be reviewed before blocking.")
        elif final_label == "TRANSACTIONAL":
            st.success("This looks like a legitimate transactional message.")
        else:
            st.success("This looks like ham (not spam).")

        saved, save_message = log_classification_event(
            message_text=user_input,
            model_prediction=model_pred,
            final_label=final_label,
            base_spam_prob=base_spam_prob,
            calibrated_spam_prob=calibrated_prob,
            model_confidence=model_conf,
            sender_id=sender_id,
            signals=signals,
            calibration_reasons=calibration_reasons,
        )

        if saved:
            st.success("Classification saved to MongoDB.")
        elif save_message:
            st.info(save_message)

        prediction_id = datetime.now(timezone.utc).isoformat()
        st.session_state.last_prediction = {
            "prediction_id": prediction_id,
            "message_text": user_input,
            "final_label": final_label,
            "model_prediction": model_pred,
        }

    last_prediction = st.session_state.last_prediction
    if last_prediction and last_prediction["final_label"] in {"SPAM", "REVIEW"}:
        st.subheader("Feedback")
        st.caption("If this was a false positive, mark it as not spam to help build future training data.")

        prediction_id = last_prediction["prediction_id"]
        already_submitted = prediction_id in st.session_state.submitted_feedback_ids

        if already_submitted:
            st.success("False-positive feedback already recorded for this prediction.")
        elif st.button("Mark as Not Spam (False Positive)", key=f"mark_not_spam_{prediction_id}"):
            feedback_saved, feedback_message = log_not_spam_feedback(
                prediction_id=prediction_id,
                message_text=last_prediction["message_text"],
                original_final_label=last_prediction["final_label"],
                model_prediction=last_prediction["model_prediction"],
                username=st.session_state.username,
            )

            if feedback_saved:
                st.session_state.submitted_feedback_ids.append(prediction_id)
                st.success("Thanks. Marked as NOT SPAM and saved for future dataset creation.")
            elif feedback_message:
                st.error(feedback_message)

# --- ADDITION 1: SECOPS DASHBOARD ---
    with st.sidebar:
        st.header("🔐 SecOps Admin")
        admin_pass = st.text_input("Enter Admin Password", type="password")
        
        if admin_pass == "hackathon2026": # Use a simple password for the demo
            st.success("Authenticated")
            if st.button("Load Cloud Analytics"):
                collection = get_collection()
                if collection is not None:
                    total_scans = collection.count_documents({})
                    spam_caught = collection.count_documents({"final_label": "SPAM"})
                    
                    st.divider()
                    st.metric("Total Scans", total_scans)
                    st.metric("Threats Blocked", spam_caught)
                    
                    # SWE Bonus: Show the raw JSON to prove cloud connectivity
                    st.write("Recent Threat Logs:")
                    recent = list(collection.find({"final_label": "SPAM"}).sort("created_at", -1).limit(3))
                    for log in recent:
                        st.json({"text": log["message_text"], "confidence": log["model_confidence"]})

if __name__ == "__main__":
    main()
