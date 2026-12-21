import re
from typing import Dict, List
from ocr_engine import TextBoxResult


class ResultValidator:
    def __init__(self, cfg: Dict, conf_threshold: float):
        self.patterns = {
            name: re.compile(pattern, re.IGNORECASE)
            for name, pattern in cfg.get("field_patterns", {}).items()
        }
        self.ambiguous_chars = set(cfg.get("ambiguous_chars", []))
        self.conf_threshold = conf_threshold

    def validate(self, boxes: List[TextBoxResult]) -> Dict:
        if not boxes:
            return {
                "full_text": "",
                "extracted_fields": {},
                "primary_id": "",
                "avg_confidence": 0.0,
                "min_confidence": 0.0,
                "fallback_disagreements": [],
                "ambiguity_flags": [],
                "status": "NO_TEXT_DETECTED",
            }

        full_text = " | ".join(b.text for b in boxes)
        confs = [b.confidence for b in boxes]
        avg_conf = round(sum(confs) / len(confs), 4)
        min_conf = round(min(confs), 4)

        # Extract structured fields
        extracted_fields: Dict[str, List[str]] = {}
        for field_name, regex in self.patterns.items():
            matches = regex.findall(full_text)
            if matches:
                extracted_fields[field_name] = list(dict.fromkeys(matches))

        # Select primary ID for the main summary column
        primary_id = ""
        for key in ("roll_number", "registration_number", "serial_number", "generic_alphanumeric_id"):
            if key in extracted_fields:
                primary_id = extracted_fields[key][0]
                break

        # Detect fallback disagreements & ambiguous characters on low-confidence boxes
        disagreements = []
        ambiguity_flags = []

        for b in boxes:
            if b.used_fallback and b.fallback_text and b.fallback_text != b.text:
                disagreements.append(f"Primary='{b.text}' vs Fallback='{b.fallback_text}'")
            if b.confidence < self.conf_threshold:
                found_ambig = sorted(set(b.text.upper()) & self.ambiguous_chars)
                if found_ambig:
                    ambiguity_flags.append(f"'{b.text}' contains {''.join(found_ambig)} (conf={b.confidence:.2f})")

        status = "VERIFIED"
        if min_conf < self.conf_threshold or disagreements:
            status = "NEEDS_REVIEW"

        return {
            "full_text": full_text,
            "extracted_fields": extracted_fields,
            "primary_id": primary_id,
            "avg_confidence": avg_conf,
            "min_confidence": min_conf,
            "fallback_disagreements": disagreements,
            "ambiguity_flags": ambiguity_flags,
            "status": status,
        }