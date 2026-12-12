"""The package as someone gets it who installs it from the repository: `pip install` of
the folder into an environment that has nothing else, then imported from somewhere that is
not the checkout. (A git URL with `subdirectory=sdk/python` builds the same folder.)"""
import os
import pathlib
import shutil
import subprocess
import zipfile

import pytest

HERE = pathlib.Path(__file__).resolve().parents[1]
MODULES = sorted(p.name for p in (HERE / "unfinished_machines").glob("*.py"))


@pytest.fixture(scope="module")
def installed(tmp_path_factory):
    if shutil.which("uv") is None:
        pytest.skip("needs uv to make an empty environment")
    tmp = tmp_path_factory.mktemp("package")
    # What a checkout holds of the package, and nothing a test run leaves beside it.
    source = tmp / "sdk-python"
    source.mkdir()
    shutil.copy(HERE / "pyproject.toml", source)
    for name in ("README.md", "LICENSE"):          # the readme pyproject.toml names; the licence, where there is one
        if (HERE / name).exists():
            shutil.copy(HERE / name, source)
    shutil.copytree(HERE / "unfinished_machines", source / "unfinished_machines",
                    ignore=shutil.ignore_patterns("__pycache__"))

    # Nothing of this run's own paths: a PYTHONPATH that names the checkout would import it from there.
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV")}

    def run(*args, cwd=tmp):
        done = subprocess.run(args, capture_output=True, text=True, timeout=600, cwd=cwd, check=False, env=env)
        assert done.returncode == 0, f"{' '.join(map(str, args))}\n{done.stdout}\n{done.stderr}"
        return done.stdout

    run("uv", "build", "--wheel", "--out-dir", tmp / "dist", source)
    (wheel,) = (tmp / "dist").glob("*.whl")
    venv = tmp / "venv"
    run("uv", "venv", "--quiet", venv)
    python = venv / "bin" / "python"
    run("uv", "pip", "install", "--quiet", "--python", python, source)       # pip install <path>
    return {"wheel": wheel, "python": python, "bin": venv / "bin", "run": run, "tmp": tmp}


def test_the_wheel_holds_the_whole_package(installed):
    with zipfile.ZipFile(installed["wheel"]) as wheel:
        names = set(wheel.namelist())
        metadata = wheel.read(next(n for n in names if n.endswith(".dist-info/METADATA"))).decode()
        entry_points = wheel.read(next(n for n in names if n.endswith("entry_points.txt"))).decode()
    assert {f"unfinished_machines/{m}" for m in MODULES} <= names
    assert "unfinished_machines/py.typed" in names          # the type hints are for the customer's checker too
    assert not [n for n in names if n.startswith(("tests/", "stacks/"))]
    assert "unfinished-machines = unfinished_machines.__main__:main" in entry_points
    needs = [line.split(":", 1)[1].strip() for line in metadata.splitlines()
             if line.startswith("Requires-Dist:") and "extra ==" not in line]
    # No exporter: spans leave through the SDK's own delivery.
    assert sorted(n.split(">")[0].split("<")[0] for n in needs) == [
        "opentelemetry-sdk", "requests"]


def test_it_imports_in_an_empty_environment_and_knows_its_version(installed):
    code = ("import importlib.metadata, pathlib, unfinished_machines as um\n"
            "from unfinished_machines import Client, begin, track_ai, track_indicator, identify, flush\n"
            "import unfinished_machines.reader, unfinished_machines.simulation\n"
            "assert 'site-packages' in um.__file__, um.__file__\n"
            "assert (pathlib.Path(um.__file__).parent / 'py.typed').exists()\n"
            "assert um.__version__ == importlib.metadata.version('unfinished-machines')\n"
            "c = Client('um_test', endpoint='http://127.0.0.1:9/v1', tracing=False)\n"
            "print(um.__version__)\n")
    out = installed["run"](installed["python"], "-c", code)
    assert out.strip() == "0.1.1"
    help_text = installed["run"](installed["bin"] / "unfinished-machines", "--help")
    assert "signup" in help_text and "check" in help_text
