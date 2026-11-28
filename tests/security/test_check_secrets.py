"""AT-13: secret scanner finds a planted fake key and the project is clean; AT-14 (static) compose isolation."""
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


def test_scanner_detects_planted_key(tmp_path):
    (tmp_path / "leak.txt").write_text("IAEDU_API_KEY=sk-usr-" + "a1b2c3d4" * 4 + "\n", encoding="utf-8")
    r = subprocess.run([sys.executable, str(ROOT / "scripts/check_secrets.py"), str(tmp_path)],
                       capture_output=True, text=True)
    assert r.returncode == 1 and "possible secret" in r.stdout and "a1b2c3d4" not in r.stdout


def test_project_is_clean():
    r = subprocess.run([sys.executable, str(ROOT / "scripts/check_secrets.py"), str(ROOT)],
                       capture_output=True, text=True)
    assert r.returncode == 0, r.stdout


def test_compose_isolation():
    c = yaml.safe_load((ROOT / "docker-compose.yml").read_text(encoding="utf-8"))["services"]
    assert c["m0"]["network_mode"] == "none"
    assert c["test"]["network_mode"] == "none"
    assert c["experiment-m"].get("network_mode") != "none"
