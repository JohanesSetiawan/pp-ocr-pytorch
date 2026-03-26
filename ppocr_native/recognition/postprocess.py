from __future__ import annotations

import re


def _normalize_whitespace(text: str) -> str:
    text = re.sub(r"\s+", " ", text.strip())
    text = re.sub(r"\s+([,.;:])", r"\1", text)
    text = re.sub(r"([([])\s+", r"\1", text)
    text = re.sub(r"([,.;:])([^\s])", r"\1 \2", text)
    return text


def _case_style(token: str) -> str:
    letters = [char for char in token if char.isalpha()]
    if not letters:
        return "raw"
    upper = sum(char.isupper() for char in letters)
    lower = sum(char.islower() for char in letters)
    if lower == 0:
        return "upper"
    if upper == 0:
        return "lower"
    if upper == 1 and token[:1].isupper() and token[1:].lower() == token[1:]:
        return "title"
    if upper / len(letters) >= 0.6:
        return "upper"
    if upper / len(letters) <= 0.4:
        return "lower"
    return "raw"


def _apply_case_style(token: str, style: str) -> str:
    if style == "upper":
        return token.upper()
    if style == "lower":
        return token.lower()
    if style == "title":
        return token.capitalize()
    return token


def _normalize_case(token: str) -> str:
    style = _case_style(token)
    if style == "raw":
        return token
    return _apply_case_style(token, style)


def _normalize_token(token: str) -> str:
    if not token or token.isspace():
        return token
    if "-" in token and token.count("-") == 1 and all(part.isalpha() for part in token.split("-")):
        return "-".join(_normalize_token(part) for part in token.split("-"))

    match = re.fullmatch(r"([^A-Za-z]*)([A-Za-z]+)([^A-Za-z]*)", token)
    if match is None:
        return token
    prefix, core, suffix = match.groups()
    return prefix + _normalize_case(core) + suffix


def postprocess_recognition_text(text: str) -> str:
    if not text:
        return ""
    text = _normalize_whitespace(text)
    tokens = text.split(" ")
    normalized = " ".join(_normalize_token(token) for token in tokens)
    return _normalize_whitespace(normalized)
