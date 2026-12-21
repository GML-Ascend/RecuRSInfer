"""Render the bundled offline reports without executing data as HTML."""

import json
import re
from pathlib import Path

_TEMPLATES = Path(__file__).with_name("templates")
_FIELD = re.compile(r"__([A-Z]+)_DATA__")


def write_page(template, dest, **datasets):
    """Substitute each JSON slot once, including when a payload contains slot names."""
    html = (_TEMPLATES / template).read_text(encoding="utf8")
    if set(_FIELD.findall(html)) != set(datasets):
        raise ValueError(f"Unexpected data fields for {template}")

    def encode(match):
        data = datasets[match.group(1)]
        return json.dumps(data, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")

    page = _FIELD.sub(encode, html)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(page, encoding="utf8")
