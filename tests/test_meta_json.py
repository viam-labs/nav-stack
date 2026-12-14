"""meta.json limits the Viam registry enforces on upload."""

import json
from pathlib import Path

META = json.loads((Path(__file__).resolve().parents[1] / "meta.json").read_text())


def test_model_descriptions_fit_the_registry_limit():
    # `viam module upload` rejects the whole upload when any is longer.
    too_long = {
        m["model"]: len(m.get("short_description", ""))
        for m in META["models"]
        if len(m.get("short_description", "")) > 100
    }
    assert too_long == {}


def test_cloud_build_makes_the_c_routines_for_each_platform():
    # build.sh compiles nav-stack's C routines on the builder's platform, and
    # the module does not start without them: every published platform is built
    # (tracer2a linux/amd64, G2 linux/arm64, Macs darwin/arm64). The setup
    # step installs a compiler on a Linux builder that has none.
    build = META["build"]
    assert set(build["arch"]) == {"linux/amd64", "linux/arm64", "darwin/arm64"}
    root = Path(__file__).resolve().parents[1]
    for script in (build["setup"], build["build"]):
        path = root / script
        assert path.is_file() and path.stat().st_mode & 0o111, script
