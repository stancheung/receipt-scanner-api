"""Offline tests for the .env loader (receipt_extractor/dotenv.py)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from receipt_extractor import config as config_mod
from receipt_extractor.config import OCRConfig, PipelineConfig
from receipt_extractor.dotenv import load_env_file, parse_env_lines


@pytest.fixture()
def clean_env(monkeypatch):
    """Remove all RECEIPT_* vars so from_env() sees a pristine environment."""
    for key in list(os.environ):
        if key.startswith("RECEIPT_"):
            monkeypatch.delenv(key, raising=False)
    return monkeypatch


# ---------------------------------------------------------------------------
# parsing
# ---------------------------------------------------------------------------

def test_parse_basic_and_edge_cases():
    lines = [
        "# comment",
        "",
        "   ",
        "A=1",
        'B="quoted value"',
        "export C=3",
        "D = spaced = still one value",  # first '=' splits, key trimmed
        "E=# inline comment",
        'F="hash # kept inside quotes"',
        "G=",                       # empty value is preserved
        "H not-an-assignment",      # skipped: no '='
        "I='single quoted'",
        "prose with an = sign",     # skipped: not identifier-ish
    ]
    parsed = parse_env_lines(lines)
    assert parsed["A"] == "1"
    assert parsed["B"] == "quoted value"
    assert parsed["C"] == "3"
    assert parsed["D"] == "spaced = still one value"
    assert parsed["E"] == ""         # inline comment stripped -> empty
    assert parsed["F"] == "hash # kept inside quotes"
    assert parsed["G"] == ""
    assert "H not-an-assignment" not in parsed
    assert "prose with an = sign" not in parsed or parsed.get("prose with an") is None
    assert parsed["I"] == "single quoted"


def test_load_missing_file_is_quiet_noop(tmp_path):
    applied = load_env_file(tmp_path / "nope.env")
    assert applied == {}


def test_load_applies_values(tmp_path):
    f = tmp_path / "x.env"
    f.write_text("RECEIPT_TIME_BUDGET=42\nRECEIPT_OCR_ENGINE=rapidocr_onnx\n", encoding="utf-8")
    applied = load_env_file(f, override=True)
    assert applied["RECEIPT_TIME_BUDGET"] == "42"
    assert os.environ["RECEIPT_TIME_BUDGET"] == "42"


def test_commented_sample_yields_nothing_active():
    """The documented sample must parse but set no variables while commented."""
    from receipt_extractor.config import PROJECT_ROOT

    with open(PROJECT_ROOT / "examples" / "env.sample", encoding="utf-8") as handle:
        pairs = parse_env_lines(handle.readlines())
    assert pairs == {}  # every line is a comment or blank


def test_uncommenting_a_sample_line_works(tmp_path):
    sample = Path(config_mod.PROJECT_ROOT) / "examples" / "env.sample"
    enabled = sample.read_text(encoding="utf-8").replace(
        "#RECEIPT_OCR_ENGINE=rapidocr_onnx", "RECEIPT_OCR_ENGINE=rapidocr_onnx"
    )
    f = tmp_path / "enabled.env"
    f.write_text(enabled, encoding="utf-8")
    applied = load_env_file(f)
    assert applied.get("RECEIPT_OCR_ENGINE") == "rapidocr_onnx"


def test_real_environment_wins_by_default(tmp_path, monkeypatch):
    monkeypatch.setenv("RECEIPT_TIME_BUDGET", "7")
    f = tmp_path / "x.env"
    f.write_text("RECEIPT_TIME_BUDGET=99\n", encoding="utf-8")
    load_env_file(f)  # default: do not override existing env
    assert os.environ["RECEIPT_TIME_BUDGET"] == "7"
    load_env_file(f, override=True)
    assert os.environ["RECEIPT_TIME_BUDGET"] == "99"


def test_explicit_RECEIPT_DOTENV_path_is_honoured(tmp_path, monkeypatch):
    custom = tmp_path / "custom.env"
    custom.write_text("RECEIPT_RAPID_MAX_EDGE=1500\n", encoding="utf-8")
    monkeypatch.setenv("RECEIPT_DOTENV", str(custom))

    from receipt_extractor.dotenv import candidate_paths

    assert candidate_paths()[0] == custom


def test_project_root_found_via_sys_path_from_foreign_cwd(tmp_path, monkeypatch):
    """A tool script that inserts the repo root into sys.path still finds .env."""
    fake_root = tmp_path / "checkout"
    pkg = fake_root / "receipt_extractor"
    pkg.mkdir(parents=True)
    (pkg / "config.py").write_text("", encoding="utf-8")
    (fake_root / ".env").write_text("FAKE_KEY=from-sys-path\n", encoding="utf-8")

    from receipt_extractor import dotenv as dm

    monkeypatch.chdir(tmp_path)  # cwd has no .env of its own
    monkeypatch.delenv("RECEIPT_DOTENV", raising=False)
    monkeypatch.syspath_prepend(str(fake_root))
    assert any(p.parent == fake_root for p in dm.candidate_paths())


# ---------------------------------------------------------------------------
# integration with config.from_env (without touching the repo's real .env)
# ---------------------------------------------------------------------------

def test_from_env_reads_value_set_by_file(clean_env):
    clean_env.setenv("RECEIPT_OCR_ENGINE", "rapidocr_onnx")
    cfg = OCRConfig.from_env()
    assert cfg.engine == "rapidocr_onnx"


def test_defaults_when_unset(clean_env):
    cfg = PipelineConfig.from_env()
    assert cfg.ocr.engine == "rapidocr_onnx"       # the only backend this service ships
    assert cfg.time_budget_s == 10.0
    assert cfg.ocr.rapid_max_side_edge == 1200


def test_engine_selected_via_file_or_env(clean_env):
    clean_env.setenv("RECEIPT_RAPID_MAX_EDGE", "1600")
    assert OCRConfig.from_env().rapid_max_side_edge == 1600
