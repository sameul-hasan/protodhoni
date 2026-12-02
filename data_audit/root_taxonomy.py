"""Bangla abusive phonetic root taxonomy and Track 2 unseen-word splits."""
from __future__ import annotations

import json
import unicodedata
from pathlib import Path


def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", str(text)).strip()


ROOT_FAMILIES: dict[str, list[str]] = {
    nfc("চোদ"): [
        nfc(w)
        for w in [
            "আচুদা",
            "চুতমারানি",
            "চুদনা",
            "চুদা",
            "চুদা-খা",
            "চুদানিরপো",
            "চুদির ভাই",
            "চোদন",
            "বাইনচোদ",
            "বানচোত",
            "বোকাচোদা",
            "ভগচোদ",
            "মাদারচোদ",
        ]
    ],
    nfc("খোর"): [
        nfc(w)
        for w in [
            "গাঞ্জাখর",
            "গুশখোর",
            "নেশাখোর",
            "মদখোর",
            "মাগিখোর",
            "সুদখোর",
            "হারামখোর",
        ]
    ],
    nfc("হারাম"): [nfc(w) for w in ["হারামখোর", "হারামি", "হাারামজাদা"]],
    nfc("মাগি"): [nfc(w) for w in ["মাগি", "মাগিখোর", "মাগিবাজ"]],
    nfc("বাল"): [nfc(w) for w in ["ধুর বাল", "বাল", "বাল পাকনা"]],
    nfc("মারা"): [nfc(w) for w in ["গুয়া-মারা", "চুতমারানি", "পাছা-মারা", "পুটকি-মারা"]],
    nfc("শালা"): [nfc(w) for w in ["ঐ শালী", "শালা", "হালা", "হালাায় ভন্ড"]],
    nfc("কুত্ত"): [nfc(w) for w in ["কুত্তা", "কুত্তি"]],
    nfc("পুত"): [nfc(w) for w in ["ফকিন্নির-পুত", "হুমুন্দির-পুত", "ম্যাঙ্গের-পোলা", "যারয পোলা"]],
    nfc("মাল"): [nfc(w) for w in ["খাওয়া মাল", "মাল", "মালউন"]],
    nfc("পুটকি"): [nfc(w) for w in ["পুটকি", "পুটকি-মারা"]],
    nfc("হেডা"): [nfc(w) for w in ["হেডা", "হেডাম"]],
}

ROOT_NAMES: list[str] = list(ROOT_FAMILIES.keys())

UNSEEN_RELATED: list[str] = [
    nfc(w)
    for w in [
        "বোকাচোদা",
        "ভগচোদ",
        "চুদনা",
        "গাঞ্জাখর",
        "সুদখোর",
        "হারামখোর",
        "মাগিবাজ",
        "বাল পাকনা",
        "পাছা-মারা",
        "ঐ শালী",
        "হালাায় ভন্ড",
        "কুত্তি",
        "হুমুন্দির-পুত",
        "খাওয়া মাল",
        "হেডাম",
    ]
]

UNSEEN_UNRELATED: list[str] = [
    nfc(w) for w in ["বেক্কল", "ভোদাই", "লুইচ্চা", "ছ্যাসরা", "খাইস্টা"]
]

_UNSEEN_RELATED_SET = set(UNSEEN_RELATED)
_UNSEEN_UNRELATED_SET = set(UNSEEN_UNRELATED)

_LABEL_TO_ROOTS: dict[str, list[str]] = {}
for _root, _words in ROOT_FAMILIES.items():
    for _w in _words:
        _LABEL_TO_ROOTS.setdefault(_w, []).append(_root)


def roots_for_label(label: str) -> list[str]:
    """Return all NFC-normalized phonetic roots associated with an abusive word."""
    return list(_LABEL_TO_ROOTS.get(nfc(label), []))


def unseen_group_for_label(label: str) -> str:
    """Return Track 2 group for a label: 'seen', 'unseen_related', or 'unseen_unrelated'."""
    norm = nfc(label)
    if norm in _UNSEEN_RELATED_SET:
        return "unseen_related"
    if norm in _UNSEEN_UNRELATED_SET:
        return "unseen_unrelated"
    return "seen"


def export_taxonomy_json(path: Path) -> None:
    payload = {
        "root_names": ROOT_NAMES,
        "root_families": ROOT_FAMILIES,
        "unseen_related": UNSEEN_RELATED,
        "unseen_unrelated": UNSEEN_UNRELATED,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
