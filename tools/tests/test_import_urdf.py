"""tools/import_urdf.py and tools/urdf_to_mjcf.py on the real CAD export."""
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "tools"))
import import_urdf  # noqa: E402

TOOL = ROOT / "tools" / "import_urdf.py"
DESCRIPTION = ROOT / "ros2" / "mcdog_description" / "urdf" / "mcdog.urdf"


def run(*args):
    return subprocess.run([sys.executable, str(TOOL), *map(str, args)], capture_output=True, text=True)


def copy_export(tmp_path, edit=None, recipe_edit=None):
    """Copy model/export + recipe to tmp, optionally edit the URDF text / recipe dict."""
    shutil.copytree(ROOT / "model" / "export", tmp_path / "export")
    recipe = yaml.safe_load((ROOT / "model" / "import.yaml").read_text())
    if recipe_edit:
        recipe_edit(recipe)
    (tmp_path / "import.yaml").write_text(yaml.safe_dump(recipe))
    urdf = tmp_path / recipe["source"]
    if edit:
        urdf.write_text(edit(urdf.read_text()))
    return tmp_path / "import.yaml"


def test_export_imports_cleanly():
    r = run("--check-only")
    assert r.returncode == 0, r.stdout + r.stderr
    assert "0 error(s)" in r.stdout


def test_description_is_valid():
    r = run("--validate", DESCRIPTION)
    assert r.returncode == 0, r.stdout


def test_wrong_axis_is_an_error(tmp_path):
    txt = DESCRIPTION.read_text()
    i = txt.index('<joint name="LF_KFE"')
    j = txt.index("<axis", i)
    k = txt.index("/>", j)
    bad = tmp_path / "bad.urdf"
    bad.write_text(txt[:j] + '<axis xyz="1 0 0"' + txt[k:])
    r = run("--validate", bad)
    assert r.returncode == 1 and "LF_KFE: axis" in r.stdout


def test_fixed_joint_and_new_part_name_are_handled(tmp_path):
    def edit(t):
        t = t.replace('name="rf_abduction_joint"\n    type="revolute"', 'name="rf_abduction_joint"\n    type="fixed"')
        # rename the link only (the mesh file keeps its name)
        return t.replace('name="rf_knee"', 'name="rf_calf"').replace('link="rf_knee"', 'link="rf_calf"')

    def recipe_edit(r):
        r["rename"]["parts"]["calf"] = "shank"

    recipe = copy_export(tmp_path, edit, recipe_edit)
    r = run("--recipe", recipe, "--check-only")
    assert r.returncode == 0, r.stdout
    assert "converted to revolute: RF_HAA" in r.stdout


def test_unmapped_part_is_reported(tmp_path):
    recipe = copy_export(tmp_path, lambda t: t.replace('name="lf_hip"', 'name="lf_femur"')
                         .replace('link="lf_hip"', 'link="lf_femur"'))
    r = run("--recipe", recipe, "--check-only")
    assert r.returncode == 1 and "missing links" in r.stdout and "lf_femur" in r.stdout


def test_combine_parallel_axis():
    I0 = np.eye(3) * 1e-4
    m, com, I = import_urdf.combine([(1.0, np.array([0.1, 0, 0]), I0), (1.0, np.array([-0.1, 0, 0]), I0)])
    assert m == 2.0 and np.allclose(com, 0)
    assert np.isclose(I[1, 1], 2e-4 + 2 * 0.01) and np.isclose(I[0, 0], 2e-4)


def test_mujoco_model_stands(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    import urdf_to_mjcf

    urdf_to_mjcf.convert(DESCRIPTION, ROOT / "config" / "robot.yaml", out_dir=tmp_path)
    shutil.copy(ROOT / "sim" / "mujoco" / "scene.xml", tmp_path / "scene.xml")
    m = mujoco.MjModel.from_xml_path(str(tmp_path / "scene.xml"))
    assert m.nu == 12
    sys.path.insert(0, str(ROOT / "sim" / "mujoco"))
    import stand_test

    assert stand_test.main(["--scene", str(tmp_path / "scene.xml"), "--seconds", "2"]) == 0
