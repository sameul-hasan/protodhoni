"""Build BAAD-Clean: audit BAAD v3 anomalies, normalize audio to 16 kHz mono, and create stratified speaker-disjoint 5-fold splits.

Usage:
    python data_audit/prepare_baad_clean.py
"""
from __future__ import annotations

import csv
import io
import json
import re
import sys
import unicodedata
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly
from sklearn.model_selection import StratifiedKFold

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_audit.root_taxonomy import (  # noqa: E402
    ROOT_FAMILIES,
    UNSEEN_RELATED,
    UNSEEN_UNRELATED,
    export_taxonomy_json,
    nfc,
    roots_for_label,
    unseen_group_for_label,
)

DATA_DIR = ROOT / "BAAD A Multipurpose Dataset for Automatic Bangla Offensive Speech Recognition"
BAAD_SUBDIR = DATA_DIR / "Bangla Abusive Audio Dataset (BAAD)"
ABUSIVE_DIR = BAAD_SUBDIR / "BAAD"
CLOSE_DIR = BAAD_SUBDIR / "Abusive Close Words"
ZIP_PATH = BAAD_SUBDIR / "BAAD.zip"
META_DIR = DATA_DIR / "Metadata"
WORK_DIR = ROOT / "work"
AUDIT_DIR = ROOT / "data_audit"

SR = 16000
MIN_SAMPLES = int(0.25 * SR)
CONFLICTING_CLOSE_WORDS = {nfc("বলদ")}
DUPLICATE_CLOSE_SUBTREE = "Abusive Close Word"
KNOWN_TYPO_LABELS = [nfc("গাউড়াা"), nfc("হাারামজাদা"), nfc("হালাায় ভন্ড"), nfc("গাঞ্জাখর")]


def label_from_folder(folder: str) -> str:
    return nfc(re.sub(r"^\d+\.\s*", "", nfc(folder)))


def speaker_num_from_file(name: str) -> str | None:
    m = re.match(r"^(\d+)", Path(name).name)
    return m.group(1) if m else None


def _col_index(cell_ref: str) -> int:
    letters = "".join(ch for ch in cell_ref if ch.isalpha())
    idx = 0
    for ch in letters:
        idx = idx * 26 + (ord(ch.upper()) - ord("A") + 1)
    return idx - 1


def read_xlsx_rows(path: Path) -> list[dict[str, str]]:
    """Read an .xlsx worksheet using stdlib zipfile + XML, supporting sharedStrings and inlineStr."""
    with zipfile.ZipFile(path) as z:
        ns = {"s": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        sst: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            root = ET.fromstring(z.read("xl/sharedStrings.xml"))
            for si in root.findall("s:si", ns):
                sst.append("".join(t.text or "" for t in si.findall(".//s:t", ns)))
        sheet = ET.fromstring(z.read("xl/worksheets/sheet1.xml"))
        table: list[list[str]] = []
        for row in sheet.findall(".//s:sheetData/s:row", ns):
            cells: dict[int, str] = {}
            max_col = -1
            for col_pos, c in enumerate(row.findall("s:c", ns)):
                ref = c.attrib.get("r", "")
                cidx = _col_index(ref) if ref else col_pos
                max_col = max(max_col, cidx)
                t = c.attrib.get("t", "")
                if t == "inlineStr":
                    val = "".join(x.text or "" for x in c.findall(".//s:t", ns))
                else:
                    v = c.find("s:v", ns)
                    if v is None or v.text is None:
                        val = ""
                    elif t == "s":
                        val = sst[int(v.text)]
                    else:
                        val = v.text
                cells[cidx] = val
            if max_col >= 0:
                table.append([cells.get(i, "") for i in range(max_col + 1)])
        if not table:
            return []
        header = [h.strip() for h in table[0]]
        records = []
        for r in table[1:]:
            if not any(cell.strip() for cell in r):
                continue
            padded = r + [""] * max(0, len(header) - len(r))
            records.append({header[i]: padded[i].strip() for i in range(len(header))})
        return records


def load_speaker_metadata() -> dict[str, dict[str, str]]:
    meta: dict[str, dict[str, str]] = {}
    sources = [
        ("a", META_DIR / "BAAD_Speaker_Information_WordWise.xlsx"),
        ("c", META_DIR / "Abusive Close Words" / "BAAD_Close-Word_Spaker_info.xlsx"),
    ]
    for prefix, xlsx_path in sources:
        for row in read_xlsx_rows(xlsx_path):
            spk_num = speaker_num_from_file(row.get("path", ""))
            if not spk_num:
                continue
            sid = f"{prefix}{spk_num}"
            gender = row.get("gender", "Unknown").strip() or "Unknown"
            district = row.get("District", "Unknown").strip() or "Unknown"
            age = row.get("Age (Years)", "").strip()
            meta[sid] = {
                "gender": gender,
                "district": district,
                "age": age,
            }
    return meta


def to_float_mono(x: np.ndarray) -> np.ndarray:
    if x.ndim > 1:
        x = x.mean(axis=1)
    if x.dtype == np.int16:
        y = x.astype(np.float32) / 32768.0
    elif x.dtype == np.int32:
        y = x.astype(np.float32) / 2147483648.0
    elif x.dtype == np.uint8:
        y = (x.astype(np.float32) - 128.0) / 128.0
    else:
        y = x.astype(np.float32)
    peak = float(np.abs(y).max()) if len(y) else 0.0
    if peak > 1.0:
        y = y / peak
    return y


def load_and_resample_wav(src: str | Path | io.BytesIO) -> tuple[np.ndarray, int]:
    sr, data = wavfile.read(src)
    x = to_float_mono(data)
    if sr != SR and len(x) > 0:
        g = int(np.gcd(sr, SR))
        x = resample_poly(x, SR // g, sr // g).astype(np.float32)
    return x, int(sr)


def trim_extreme_silence(x: np.ndarray, pad: int = int(0.05 * SR)) -> np.ndarray:
    """Trim leading/trailing silence below -45 dB relative to peak while keeping >= 0.25 s."""
    if len(x) <= MIN_SAMPLES:
        return x
    hop = 160
    win = 400
    if len(x) < win:
        return x
    n_frames = (len(x) - win) // hop + 1
    rms = np.array(
        [np.sqrt(np.mean(x[i * hop : i * hop + win] ** 2) + 1e-12) for i in range(n_frames)],
        dtype=np.float32,
    )
    thresh = max(float(rms.max()) * 10 ** (-45 / 20), 1e-4)
    active = np.where(rms >= thresh)[0]
    if len(active) == 0:
        return x
    start = max(0, int(active[0]) * hop - pad)
    end = min(len(x), int(active[-1]) * hop + win + pad)
    trimmed = x[start:end]
    if len(trimmed) < MIN_SAMPLES:
        center = (start + end) // 2
        half = MIN_SAMPLES // 2
        s = max(0, center - half)
        e = min(len(x), s + MIN_SAMPLES)
        s = max(0, e - MIN_SAMPLES)
        return x[s:e]
    return trimmed


def assign_stratified_5fold(
    speaker_meta: dict[str, dict[str, str]],
    abusive_speakers: list[str],
    close_speakers: list[str],
    seed: int = 42,
) -> dict[str, int]:
    speaker_to_fold: dict[str, int] = {}
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    for spk_list in (sorted(abusive_speakers), sorted(close_speakers)):
        strata = []
        for sid in spk_list:
            m = speaker_meta.get(sid, {})
            gender = m.get("gender", "Unknown")
            is_dhaka = "Dhaka" if m.get("district", "") == "Dhaka" else "Other"
            strata.append(f"{gender}_{is_dhaka}")
        # Fallback to gender only if any stratum has < 5 members
        counts = Counter(strata)
        if any(c < 5 for c in counts.values()):
            strata = [speaker_meta.get(sid, {}).get("gender", "Unknown") for sid in spk_list]
        for fold_idx, (_, test_idx) in enumerate(skf.split(spk_list, strata)):
            for idx in test_idx:
                speaker_to_fold[spk_list[idx]] = int(fold_idx)

    # Assert zero speaker overlap across folds
    fold_sets = [set() for _ in range(5)]
    for sid, f in speaker_to_fold.items():
        fold_sets[f].add(sid)
    for i in range(5):
        for j in range(i + 1, 5):
            assert fold_sets[i].isdisjoint(fold_sets[j]), f"Speaker leakage between folds {i} and {j}"
    return speaker_to_fold


def main() -> None:
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    speaker_meta = load_speaker_metadata()
    records: list[dict] = []
    audio_chunks: list[np.ndarray] = []
    orig_srs: Counter[int] = Counter()

    # 1. Audit extracted BAAD folder vs BAAD.zip
    extracted_wavs = {
        nfc(p.relative_to(BAAD_SUBDIR).as_posix())
        for p in ABUSIVE_DIR.rglob("*.wav")
    } if ABUSIVE_DIR.exists() else set()

    zip_wavs: list[str] = []
    raw_abusive_folders: set[str] = set()
    folder_to_norm_label: dict[str, str] = {}

    with zipfile.ZipFile(ZIP_PATH) as z:
        for name in sorted(z.namelist()):
            if not name.lower().endswith(".wav"):
                continue
            norm_name = nfc(name)
            zip_wavs.append(norm_name)
            parts = norm_name.split("/")
            raw_folder = parts[-2]
            raw_abusive_folders.add(raw_folder)
            label = label_from_folder(raw_folder)
            folder_to_norm_label[raw_folder] = label
            spk_num = speaker_num_from_file(parts[-1])
            assert spk_num is not None, f"Non-numeric speaker in {norm_name}"
            speaker = f"a{spk_num}"

            wav, sr = load_and_resample_wav(io.BytesIO(z.read(name)))
            orig_srs[sr] += 1
            wav = trim_extreme_silence(wav)
            pcm = np.clip(np.round(wav * 32767.0), -32768, 32767).astype(np.int16)
            audio_chunks.append(pcm)

            meta = speaker_meta.get(speaker, {"gender": "Unknown", "district": "Unknown", "age": ""})
            records.append(
                {
                    "idx": len(records),
                    "label": label,
                    "raw_folder": raw_folder,
                    "speaker": speaker,
                    "gender": meta["gender"],
                    "district": meta["district"],
                    "age": meta["age"],
                    "set": "abusive",
                    "is_abusive": 1,
                    "roots": "|".join(roots_for_label(label)),
                    "unseen_group": unseen_group_for_label(label),
                    "n_samples": len(pcm),
                    "orig_sr": sr,
                    "source": norm_name,
                }
            )

    missing_from_extracted = sorted(set(zip_wavs) - extracted_wavs)
    label_to_folders: dict[str, list[str]] = defaultdict(list)
    for raw_f, lbl in folder_to_norm_label.items():
        label_to_folders[lbl].append(raw_f)
    duplicate_abusive_folders = {lbl: sorted(fs) for lbl, fs in label_to_folders.items() if len(fs) > 1}

    # 2. Ingest top-level close-word folders (ignoring duplicate subtree and 'বলদ')
    close_raw_top_dirs = sorted(p for p in CLOSE_DIR.iterdir() if p.is_dir())
    close_dropped_conflicting = 0
    close_unique_labels: set[str] = set()

    for folder in close_raw_top_dirs:
        if nfc(folder.name) == DUPLICATE_CLOSE_SUBTREE:
            continue
        raw_folder = nfc(folder.name)
        label = label_from_folder(raw_folder)
        if label in CONFLICTING_CLOSE_WORDS:
            close_dropped_conflicting += len(list(folder.glob("*.wav")))
            continue
        close_unique_labels.add(label)
        for wav_path in sorted(folder.glob("*.wav")):
            spk_num = speaker_num_from_file(wav_path.name)
            assert spk_num is not None, f"Non-numeric close speaker in {wav_path}"
            speaker = f"c{spk_num}"
            wav, sr = load_and_resample_wav(wav_path)
            orig_srs[sr] += 1
            wav = trim_extreme_silence(wav)
            pcm = np.clip(np.round(wav * 32767.0), -32768, 32767).astype(np.int16)
            audio_chunks.append(pcm)

            meta = speaker_meta.get(speaker, {"gender": "Unknown", "district": "Unknown", "age": ""})
            records.append(
                {
                    "idx": len(records),
                    "label": label,
                    "raw_folder": raw_folder,
                    "speaker": speaker,
                    "gender": meta["gender"],
                    "district": meta["district"],
                    "age": meta["age"],
                    "set": "close_word",
                    "is_abusive": 0,
                    "roots": "",
                    "unseen_group": "close_word",
                    "n_samples": len(pcm),
                    "orig_sr": sr,
                    "source": nfc(wav_path.relative_to(DATA_DIR).as_posix()),
                }
            )

    abusive_speakers = sorted({r["speaker"] for r in records if r["set"] == "abusive"})
    close_speakers = sorted({r["speaker"] for r in records if r["set"] == "close_word"})
    speaker_to_fold = assign_stratified_5fold(speaker_meta, abusive_speakers, close_speakers, seed=42)

    for r in records:
        r["fold"] = speaker_to_fold[r["speaker"]]

    # 3. Save audio cache
    offsets = np.zeros(len(audio_chunks) + 1, dtype=np.int64)
    for i, chunk in enumerate(audio_chunks):
        offsets[i + 1] = offsets[i] + len(chunk)
    concat_audio = np.concatenate(audio_chunks)
    np.savez(WORK_DIR / "clips.npz", audio=concat_audio, offsets=offsets)

    # 4. Save manifest.csv
    fieldnames = [
        "idx", "label", "raw_folder", "speaker", "gender", "district", "age",
        "set", "is_abusive", "roots", "fold", "unseen_group", "n_samples", "orig_sr", "source",
    ]
    with open(WORK_DIR / "manifest.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    # 5. Export canonical splits_5fold.json & root_taxonomy.json
    fold_summary = {}
    for fold_idx in range(5):
        fold_spks = [s for s, fld in speaker_to_fold.items() if fld == fold_idx]
        ab_spks = [s for s in fold_spks if s.startswith("a")]
        cl_spks = [s for s in fold_spks if s.startswith("c")]
        fold_rows = [r for r in records if r["fold"] == fold_idx]
        fold_summary[str(fold_idx)] = {
            "abusive_speakers": sorted(ab_spks),
            "close_speakers": sorted(cl_spks),
            "n_abusive_clips": sum(1 for r in fold_rows if r["is_abusive"] == 1),
            "n_close_clips": sum(1 for r in fold_rows if r["is_abusive"] == 0),
            "abusive_gender_counts": dict(Counter(speaker_meta.get(s, {}).get("gender", "Unknown") for s in ab_spks)),
            "close_gender_counts": dict(Counter(speaker_meta.get(s, {}).get("gender", "Unknown") for s in cl_spks)),
        }

    splits_payload = {
        "seed": 42,
        "n_folds": 5,
        "speaker_to_fold": speaker_to_fold,
        "unseen_related": UNSEEN_RELATED,
        "unseen_unrelated": UNSEEN_UNRELATED,
        "fold_summary": fold_summary,
    }
    (AUDIT_DIR / "splits_5fold.json").write_text(
        json.dumps(splits_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    export_taxonomy_json(AUDIT_DIR / "root_taxonomy.json")

    # 6. Export baad_audit_report.json
    abusive_labels = sorted({r["label"] for r in records if r["is_abusive"] == 1})
    audit_report = {
        "zip_abusive_clips": len(zip_wavs),
        "extracted_abusive_clips": len(extracted_wavs),
        "missing_from_extracted_count": len(missing_from_extracted),
        "missing_from_extracted_examples": missing_from_extracted[:20],
        "raw_abusive_folders_count": len(raw_abusive_folders),
        "unique_abusive_labels_count": len(abusive_labels),
        "duplicate_abusive_folders": duplicate_abusive_folders,
        "known_typo_labels_present": [t for t in KNOWN_TYPO_LABELS if t in abusive_labels],
        "close_word_duplicate_subtree_ignored": DUPLICATE_CLOSE_SUBTREE,
        "close_word_conflicting_dropped": sorted(CONFLICTING_CLOSE_WORDS),
        "close_word_dropped_clip_count": close_dropped_conflicting,
        "unique_clean_close_labels_count": len(close_unique_labels),
        "clean_close_clips": sum(1 for r in records if r["set"] == "close_word"),
        "total_clean_clips": len(records),
        "abusive_speakers_count": len(abusive_speakers),
        "close_speakers_count": len(close_speakers),
        "original_sample_rates": {str(k): v for k, v in sorted(orig_srs.items())},
        "target_sample_rate": SR,
        "root_families_count": len(ROOT_FAMILIES),
        "unseen_related_count": len(UNSEEN_RELATED),
        "unseen_unrelated_count": len(UNSEEN_UNRELATED),
        "fold_summary": fold_summary,
    }
    (WORK_DIR / "baad_audit_report.json").write_text(
        json.dumps(audit_report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )

    print(
        f"BAAD-Clean ready: {len(records)} clips "
        f"({len(zip_wavs)} abusive across {len(abusive_labels)} labels / {len(abusive_speakers)} speakers, "
        f"{audit_report['clean_close_clips']} close words across {len(close_unique_labels)} labels / {len(close_speakers)} speakers)."
    )
    print(f"Audit report -> {WORK_DIR / 'baad_audit_report.json'}")


if __name__ == "__main__":
    main()
