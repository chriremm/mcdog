"""tools/import_urdf.py on the generator URDF and on deliberately broken copies."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
TOOL = ROOT / "tools" / "import_urdf.py"
SRC = ROOT / "model" / "generator" / "urdf" / "quadruped.urdf"


def run(urdf, *extra):
    return subprocess.run([sys.executable, str(TOOL), str(urdf), "--check-only", *extra],
                          capture_output=True, text=True)


def test_generator_urdf_passes():
    r = run(SRC)
    assert r.returncode == 0, r.stdout + r.stderr
    assert "0 error(s)" in r.stdout


def test_wrong_axis_and_missing_joint_are_errors(tmp_path):
    bad = tmp_path / "bad.urdf"
    txt = SRC.read_text()
    # flip the LF knee axis
    i = txt.index('<joint name="LF_KFE"')
    j = txt.index('<axis xyz="0 1 0"/>', i)
    bad.write_text(txt[:j] + '<axis xyz="0 -1 0"/>' + txt[j + len('<axis xyz="0 1 0"/>'):])
    r = run(bad)
    assert r.returncode == 1 and "LF_KFE: axis" in r.stdout

    bad.write_text(txt.replace('name="RH_HAA"', 'name="rh_hip_roll"'))
    r = run(bad)
    assert r.returncode == 1 and "missing joints" in r.stdout


def test_rename_map(tmp_path):
    renamed = tmp_path / "cad.urdf"
    renamed.write_text(SRC.read_text().replace('name="RH_HAA"', 'name="rh_hip_roll"'))
    m = tmp_path / "rename.yaml"
    m.write_text("joints:\n  rh_hip_roll: RH_HAA\n")
    r = run(renamed, "--rename", str(m))
    assert r.returncode == 0, r.stdout
