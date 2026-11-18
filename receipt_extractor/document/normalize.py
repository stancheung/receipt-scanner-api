"""Text normalisation.

Rules of engagement:
  * the original OCR string is never destroyed -- callers keep ``raw`` and get
    ``normalized`` alongside it;
  * normalisation must be *safe*: we only rewrite things we are confident
    about (fullwidth forms, whitespace, explicit currency variants);
  * money parsing is deliberately permissive on input and strict on output.
"""

from __future__ import annotations

import re
import unicodedata
from decimal import Decimal, InvalidOperation


# ---------------------------------------------------------------------------
# characters / whitespace
# ---------------------------------------------------------------------------

_WHITESPACE_RE = re.compile(r"[\s\u3000\u00a0]+")

# currency markers, longest first so that "CNY" wins over "C"
CURRENCY_MARKERS = (
    "rmb",
    "cny",
    "usd",
    "eur",
    "hkd",
    "jpy",
    "¥",
    "￥",
    "$",
    "€",
    "£",
    "元",
    "人民币",
)

# OCR confusions that are safe to undo *inside a pure number*.
_DIGIT_CONFUSIONS = {
    "O": "0",
    "o": "0",
    "D": "0",
    "Q": "0",
    "I": "1",
    "l": "1",
    "|": "1",
    "Z": "2",
    "S": "5",
    "B": "8",
    "g": "9",
}

# Chinese financial labels are frequently OCR'd with a trailing colon or with
# fullwidth punctuation; the label table is matched against this stripped form.
_LABEL_NOISE_RE = re.compile(r"[\s\u3000:：,，.。;；\-_/\\()（）\[\]【】'\"*·]+")


def to_halfwidth(text: str) -> str:
    """Fullwidth -> halfwidth via NFKC (￥->¥, ＲＭＢ->RMB, ２８４->284)."""
    return unicodedata.normalize("NFKC", text)


def collapse_whitespace(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def normalize_text(text: str) -> str:
    """Generic, field-independent normalisation of one OCR string."""
    out = to_halfwidth(text or "")
    out = out.replace("\u3002", ".")  # 。 -> .  (receipts print this as a decimal point)
    out = collapse_whitespace(out)
    return out


def normalize_label(text: str) -> str:
    """Normalised form used to look a string up in the vocabulary.

    Case folded, whitespace and separator punctuation removed, halfwidth only.
    ``"小计:"`` -> ``"小计"``, ``"Sub-Total"`` -> ``"subtotal"``.
    """
    out = to_halfwidth(text or "").lower()
    out = _LABEL_NOISE_RE.sub("", out)
    return out


# ---------------------------------------------------------------------------
# money
# ---------------------------------------------------------------------------

# 1,234.56 / 1234,56 / 284.20 / 284,20 / 12.5 / 5
_NUMBER_RE = re.compile(r"\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?")

# A "money-looking" string: optional sign, optional currency, number,
# optional trailing currency.
_MONEY_RE = re.compile(
    r"""
    ^[\s\-+(]*                                   # leading noise
    (?P<prefix>rmb|cny|usd|eur|hkd|jpy|¥|\$|€|£|元|人民币)?[\s]*
    (?P<number>\d{1,3}(?:[.,]\d{3})+(?:[.,]\d{1,2})?|\d+(?:[.,]\d{1,2})?)
    [\s]*
    (?P<suffix>rmb|cny|usd|eur|hkd|jpy|¥|\$|€|£|元|人民币)?
    [\s\)\]\-]*$                                  # trailing noise, incl. accounting "4.50-"
    """,
    re.IGNORECASE | re.VERBOSE,
)

# things that look numeric but are not prices
_NOT_MONEY_PATTERNS = (
    re.compile(r"^\d{4}[-/.]\d{1,2}[-/.]\d{1,2}"),      # date
    re.compile(r"^\d{1,2}:\d{2}(:\d{2})?$"),             # time
    re.compile(r"^\d{6,}$"),                              # long ids / phone
    re.compile(r"^[\d\s\-]{9,}$"),                        # spaced phone / txn
    re.compile(r"^\d+(\.\d+)?\s*%$"),                     # percentage
)


def _fix_number(token: str) -> str | None:
    """Turn a permissive number string into a plain ``1234.56`` form."""
    token = token.strip()
    if not token:
        return None
    has_dot = "." in token
    has_comma = "," in token
    if has_dot and has_comma:
        # 1,234.56  or  1.234,56 -> the *last* separator is the decimal point
        if token.rfind(".") > token.rfind(","):
            token = token.replace(",", "")
        else:
            token = token.replace(".", "").replace(",", ".")
    elif has_comma:
        # "284,20" (2 digits after) is a decimal comma; "1,234" is a separator;
        # "1,234,56" is thousands + decimal comma
        parts = token.split(",")
        if len(parts) == 2 and len(parts[1]) in (1, 2) and len(parts[0]) <= 3 and len(parts[0]) >= 1:
            # ambiguous: "1,50" as thousands-separated 150 is very unlikely on a
            # receipt, decimal comma is the pragmatic reading
            token = parts[0] + "." + parts[1]
        else:
            token = token.replace(",", "")
    # strip redundant leading zeros in the integer part
    if "." in token:
        integer, _, fraction = token.partition(".")
        integer = integer.lstrip("0") or "0"
        return f"{integer}.{fraction}"
    return token.lstrip("0") or "0"


def _sign_of(text: str) -> int:
    """-1 for a negative amount (discount/refund rows), else +1.

    Receipts print discounts as ``-4.50`` (leading minus) or, less often,
    ``4.50-`` (accounting style).  The number regex treats a leading ``-`` as
    noise, so without this a promo row became a *positive* item price: the
    Circle K capture summed to 36.00 + 4.50 instead of balancing at 31.50.
    Spaces are tolerated because OCR splits ``- 4.50``.
    """
    stripped = text.strip()
    if re.match(r"^-\s*(?:rmb|cny|usd|eur|hkd|jpy|¥|\$|€|£)?\s*\d", stripped, re.IGNORECASE):
        return -1
    if re.search(r"\d\s*-\s*$", stripped):
        return -1
    return 1


def parse_money(raw: str) -> Decimal | None:
    """Parse a monetary value out of an OCR string.

    Returns ``None`` when the string is not a plausible single money value.
    """
    if raw is None:
        return None
    text = normalize_text(raw)
    if not text:
        return None
    for pattern in _NOT_MONEY_PATTERNS:
        if pattern.match(text.replace(" ", "")):
            return None
    match = _MONEY_RE.match(text)
    if not match:
        return None
    fixed = _fix_number(match.group("number"))
    if fixed is None:
        return None
    try:
        value = Decimal(fixed)
    except InvalidOperation:
        return None
    if value.copy_abs() > Decimal("99999999"):
        return None
    return value * _sign_of(text)


def money_to_str(value: Decimal) -> str:
    """Canonical string form used in the output JSON (2 decimal places)."""
    quantized = value.quantize(Decimal("0.01"))
    return f"{quantized:.2f}"


def looks_numeric(text: str) -> bool:
    """True when the string is essentially only digits / money punctuation."""
    stripped = re.sub(r"[\d\s.,:/\-+%¥$€£()\[\]]", "", normalize_text(text))
    return stripped == ""


def count_digits(text: str) -> int:
    return sum(ch.isdigit() for ch in text or "")


def digit_ratio(text: str) -> float:
    if not text:
        return 0.0
    return count_digits(text) / len(text)


def repair_numeric_confusions(text: str) -> str:
    """Undo common digit confusions, but only when the string is nearly numeric."""
    if not text:
        return text
    normalized = normalize_text(text)
    if digit_ratio(normalized) < 0.5:
        return normalized
    return "".join(_DIGIT_CONFUSIONS.get(ch, ch) for ch in normalized)


def has_currency_symbol(text: str) -> bool:
    normalized = normalize_text(text).lower()
    return any(marker.lower() in normalized for marker in CURRENCY_MARKERS)


def embedded_money(text: str) -> Decimal | None:
    """Money value embedded in a longer OCR string (label + amount in one box).

    PaddleOCR often returns ``"结算金额: 284.20 CNY"`` as a single token.  We only
    accept the embedded value when it is unambiguous: exactly one number, and
    either a currency marker or an explicit decimal separator present.  That
    keeps item counts (``"总计 3"``) and transaction ids out.
    """
    normalized = normalize_text(text)
    if not normalized:
        return None
    candidates = money_candidates_in_text(normalized)
    if len(candidates) != 1:
        return None
    token = candidates[0]
    if not (has_currency_symbol(normalized) or "." in token or "," in token):
        return None
    return parse_money(token)


def money_candidates_in_text(text: str) -> list[str]:
    """All money-looking substrings of a string, in order of appearance."""
    normalized = normalize_text(text)
    found: list[str] = []
    for match in _NUMBER_RE.finditer(normalized):
        token = match.group(0)
        if parse_money(token) is not None:
            found.append(token)
    return found
