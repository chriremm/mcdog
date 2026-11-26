"""tools/vendor_cad.py and the licence state of model/vendor/."""
import subprocess
import sys
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import vendor_cad  # noqa: E402

VENDOR = ROOT / "model" / "vendor"


def git_tracked(path):
    out = subprocess.run(["git", "ls-files", str(path)], cwd=ROOT, capture_output=True, text=True)
    return out.returncode == 0 and out.stdout.strip() != ""


def test_manifest_entries_complete():
    for f in vendor_cad.load():
        for key in ("path", "part", "source", "how", "licence"):
            assert f.get(key), f"{f.get('path')}: '{key}' missing"
        assert f["source"].startswith("https://")


def test_non_redistributable_files_not_committed():
    for f in vendor_cad.load():
        assert not git_tracked(f["abs"]), f"{f['path']} must not be committed (no licence)"


def test_ignored_so_nobody_commits_them():
    ignore = (ROOT / ".gitignore").read_text().splitlines()
    for f in vendor_cad.load():
        assert f"model/vendor/{f['path']}" in ignore


def test_raspberry_pi_licence_stays_with_model():
    assert (VENDOR / "raspberry_pi_5_reference_v1.1.obj").is_file()
    assert "MIT License" in (VENDOR / "raspberry_pi_5_LICENSE.txt").read_text()


def test_reports_missing_and_check_fails(tmp_path, capsys):
    m = tmp_path / "third_party.yaml"
    m.write_text(yaml.safe_dump({"files": [
        {"path": "a.step", "part": "A", "source": "https://x", "how": "dl", "licence": "none"},
        {"path": "b.step", "part": "B", "source": "https://y", "how": "dl", "licence": "none"},
    ]}))
    (tmp_path / "b.step").write_text("x")
    assert [f["path"] for f in vendor_cad.missing(m)] == ["a.step"]
    assert vendor_cad.main(["--manifest", str(m)]) == 0
    assert vendor_cad.main(["--manifest", str(m), "--check"]) == 1
    out = capsys.readouterr().out
    assert "[missing] a.step" in out and "[ok] b.step" in out and "https://x" in out
    (tmp_path / "a.step").write_text("x")
    assert vendor_cad.main(["--manifest", str(m), "--check"]) == 0
