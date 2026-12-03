"""Unit and integration tests for ProtoDhoni and BAAD-Clean invariants."""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_audit.root_taxonomy import ROOT_NAMES, UNSEEN_RELATED, UNSEEN_UNRELATED, nfc  # noqa: E402
from protodhoni.audio import WIN  # noqa: E402
from protodhoni.frontend import LogMelFrontend, ParametricGaborFilterbank  # noqa: E402
from protodhoni.model import ProtoDhoni, load_checkpoint, save_checkpoint  # noqa: E402
from protodhoni.prototypes import EVTTriStateCalibrator  # noqa: E402

SCHEMA_KEYS = {"decision", "word", "matched_root", "confidence", "margin_score", "span_sec"}


def test_gabor_filterbank_bounds_and_gradients() -> None:
    fb = ParametricGaborFilterbank(n_filters=64)
    x = torch.randn(2, WIN)
    feat = fb(x)
    assert feat.shape == (2, 64, 150)
    assert torch.isfinite(feat).all()

    params = fb.get_physical_params()
    f_c = np.array(params["f_c_hz"])
    sigma_ms = np.array(params["sigma_ms"])
    assert (f_c >= 50.0).all() and (f_c <= 7600.0).all()
    assert (sigma_ms >= 1.5).all() and (sigma_ms <= 12.0).all()

    loss = feat.pow(2).mean()
    loss.backward()
    assert fb.fc_raw.grad is not None and fb.fc_raw.grad.abs().sum() > 0
    assert fb.sigma_raw.grad is not None and fb.sigma_raw.grad.abs().sum() > 0


def test_logmel_frontend_shape() -> None:
    lm = LogMelFrontend(n_mels=64)
    x = torch.randn(2, WIN)
    feat = lm(x)
    assert feat.shape == (2, 64, 151)
    assert torch.isfinite(feat).all()


@pytest.mark.parametrize("frontend_type", ["gabor", "logmel"])
@pytest.mark.parametrize("use_repulsion,use_roots", [(True, True), (False, True), (True, False)])
def test_protodhoni_forward_and_losses(frontend_type: str, use_repulsion: bool, use_roots: bool) -> None:
    words = ["চুদা", "হারামখোর", "মাল", "গাধা"]
    roots = ROOT_NAMES
    model = ProtoDhoni(
        word_names=words,
        root_names=roots,
        frontend_type=frontend_type,
        use_roots=use_roots,
    )
    x = torch.randn(4, WIN)
    word_tgt = torch.tensor([0, 1, -1, -1], dtype=torch.long)
    root_tgt = torch.zeros(4, len(roots), dtype=torch.float32)
    root_tgt[0, 0] = 1.0
    root_tgt[1, 2] = 1.0
    is_ab = torch.tensor([1, 1, 0, 0], dtype=torch.long)

    out = model(x)
    assert out["z_word"].shape == (4, 192)
    assert out["z_root_seq"].dim() == 3 and out["z_root_seq"].shape[0] == 4 and out["z_root_seq"].shape[2] == 192
    assert torch.allclose(out["z_word"].norm(dim=-1), torch.ones(4), atol=1e-4)
    assert torch.allclose(out["z_root_seq"].norm(dim=-1), torch.ones(4, out["z_root_seq"].shape[1]), atol=1e-4)

    loss, stats = model.head.compute_losses(
        out["z_word"],
        out["z_root_seq"],
        word_tgt,
        root_tgt,
        is_ab,
        use_repulsion=use_repulsion,
        use_roots=use_roots,
    )
    assert torch.isfinite(loss)
    loss.backward()
    assert stats["loss_total"] >= 0.0
    assert model.encoder.proj_word[0].weight.grad is not None
    if use_roots:
        assert model.encoder.proj_root[0].weight.grad is not None
        assert model.encoder.proj_root[0].weight.grad.abs().sum() > 0


def test_tristate_calibrator_schema_and_roundtrip(tmp_path: Path) -> None:
    words = ["হারামখোর", "বাইনচোদ"]
    roots = ["চোদ", "হারাম"]
    w2r = {"হারামখোর": ["হারাম"], "বাইনচোদ": ["চোদ"]}
    cal = EVTTriStateCalibrator(
        tau_word_cos=0.60,
        tau_evt=0.10,
        tau_root_unseen=0.55,
        tau_open_cone=0.45,
        use_evt=True,
        use_roots=True,
        global_weibull=(2.0, 0.05, 0.30),
    )

    # 1. ABUSIVE
    d1 = cal.decide(np.array([0.85, 0.10]), np.array([0.10, 0.78]), words, roots, w2r, span_sec=[0.2, 1.1])
    assert set(d1.keys()) == SCHEMA_KEYS
    assert d1["decision"] == "ABUSIVE"
    assert d1["word"] == "হারামখোর"
    assert d1["matched_root"] == "হারাম"
    assert d1["span_sec"] == [0.2, 1.1]

    # 2. SUSPECTED_UNSEEN
    d2 = cal.decide(np.array([0.20, 0.35]), np.array([0.74, 0.12]), words, roots, w2r, span_sec=[0.3, 1.2])
    assert set(d2.keys()) == SCHEMA_KEYS
    assert d2["decision"] == "SUSPECTED_UNSEEN"
    assert d2["word"] is None
    assert d2["matched_root"] == "চোদ"
    assert d2["span_sec"] == [0.3, 1.2]

    # 3. NON_ABUSIVE
    d3 = cal.decide(np.array([0.12, 0.08]), np.array([0.15, 0.11]), words, roots, w2r, span_sec=[0.2, 1.0])
    assert set(d3.keys()) == SCHEMA_KEYS
    assert d3["decision"] == "NON_ABUSIVE"
    assert d3["word"] is None
    assert d3["matched_root"] is None
    assert d3["span_sec"] is None

    # Checkpoint save/load roundtrip + predict_structured
    model = ProtoDhoni(word_names=words, root_names=roots, word_to_roots=w2r)
    model.calibrator = EVTTriStateCalibrator.from_dict(cal.to_dict())
    ckpt_path = tmp_path / "model.pt"
    save_checkpoint(model, ckpt_path)
    loaded, _ = load_checkpoint(ckpt_path)
    pred = loaded.predict_structured(np.random.randn(WIN).astype(np.float32))
    assert set(pred.keys()) == SCHEMA_KEYS
    assert pred["decision"] in {"ABUSIVE", "SUSPECTED_UNSEEN", "NON_ABUSIVE"}
    assert 0.0 <= pred["confidence"] <= 1.0


def test_baad_clean_splits_and_audit_invariants() -> None:
    manifest_path = ROOT / "work" / "manifest.csv"
    splits_path = ROOT / "data_audit" / "splits_5fold.json"
    if not manifest_path.exists() or not splits_path.exists():
        pytest.skip("BAAD-Clean cache not generated yet")

    with open(manifest_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    splits = json.loads(splits_path.read_text(encoding="utf-8"))

    ab_rows = [r for r in rows if r["set"] == "abusive"]
    cl_rows = [r for r in rows if r["set"] == "close_word"]
    assert len(ab_rows) == 5277
    assert len({r["label"] for r in ab_rows}) == 112
    assert len({r["label"] for r in cl_rows}) == 40
    assert nfc("বলদ") not in {r["label"] for r in cl_rows}
    assert len(UNSEEN_RELATED) == 15
    assert len(UNSEEN_UNRELATED) == 5

    # Zero speaker overlap across folds
    fold_spks = [set() for _ in range(5)]
    for r in rows:
        fold_spks[int(r["fold"])].add(r["speaker"])
    for i in range(5):
        for j in range(i + 1, 5):
            assert fold_spks[i].isdisjoint(fold_spks[j])
    assert len(splits["speaker_to_fold"]) == 83


def test_mil_root_scanning_gradients() -> None:
    model = ProtoDhoni(word_names=["চুদা", "গাধা"], root_names=ROOT_NAMES)
    x = torch.randn(3, WIN)
    out = model(x)
    assert out["root_cos_seq"].shape == (3, 75, len(ROOT_NAMES))
    assert out["root_cos"].shape == (3, len(ROOT_NAMES))
    assert out["attn_root"].shape == (3, 75)
    assert torch.allclose(out["attn_root"].sum(dim=-1), torch.ones(3), atol=1e-4)

    word_tgt = torch.tensor([0, 1, -1], dtype=torch.long)
    root_tgt = torch.zeros(3, len(ROOT_NAMES), dtype=torch.float32)
    root_tgt[0, 0] = 1.0
    is_ab = torch.tensor([1, 1, 0], dtype=torch.long)
    loss, _ = model.head.compute_losses(out["z_word"], out["z_root_seq"], word_tgt, root_tgt, is_ab)
    loss.backward()
    assert model.head.root_prototypes.grad is not None
    assert model.head.root_prototypes.grad.abs().sum() > 0


@pytest.mark.parametrize("model_name", ["dscnn", "matchboxnet", "bcresnet", "resnet18"])
def test_compact_neural_baselines(model_name: str) -> None:
    from protodhoni.baselines import build_baseline

    net = build_baseline(model_name, n_classes=10)
    x = torch.randn(2, WIN)
    logits, emb = net(x)
    assert logits.shape == (2, 10)
    assert emb.ndim == 2 and emb.shape[0] == 2
    loss = logits.pow(2).mean()
    loss.backward()
    assert torch.isfinite(loss)


def test_onnx_export_and_parity(tmp_path: Path) -> None:
    from protodhoni.export_onnx import export_and_profile

    model = ProtoDhoni(word_names=["চুদা", "গাধা"], root_names=ROOT_NAMES)
    ckpt = tmp_path / "ckpt.pt"
    onnx_file = tmp_path / "protodhoni.onnx"
    save_checkpoint(model, ckpt)

    profile = export_and_profile(ckpt, onnx_file, n_warmup=2, n_runs=5)
    assert onnx_file.exists()
    assert profile["max_abs_diff"] < 1e-4
    assert profile["onnx_size_mb"] > 0.0
    assert profile["cpu_latency_ms_per_clip"] > 0.0

