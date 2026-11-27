"""Startup check: is the installed environment the pinned one (requirements-pose.lock.txt), the environment the scorers were frozen in?

The frozen scorers' numbers depend on the numerical libraries: numpy 2.2.6 instead of 2.5.3 moved V1 upper's distances by up to 3e-5 and
changed its fingerprint. The app still runs in another environment, but it says so at start, so a score is never silently computed in an
unchecked one. torch and torchvision are pinned without their build suffix, as the build follows the machine (the freeze used +cu130).
"""
from importlib import metadata

from packaging.markers import Marker
from packaging.utils import canonicalize_name

from courtvision.pose.shot_index import ROOT

LOCK = ROOT / "requirements" / "requirements-pose.lock.txt"
FREEZE_BUILD = {"torch": "cu130", "torchvision": "cu130"}      # the build the scorers were frozen with
EXPORT_ONLY = ("nncf", "onnxslim")                            # belong in .venv-export (requirements-export.txt), never in the app's


def pinned(path=LOCK):
    """{canonical name: version} from a lock file of ``name==version [; marker]`` lines; lines whose marker excludes this machine are left out."""
    pins = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        requirement, _, marker = line.partition(";")
        if marker.strip() and not Marker(marker.strip()).evaluate():
            continue
        name, _, version = requirement.strip().partition("==")
        pins[canonicalize_name(name)] = version.strip()
    return pins


def installed_version(name):
    try:
        return metadata.version(name)
    except metadata.PackageNotFoundError:
        return None


def differences(pins=None, installed=installed_version):
    """Lines describing every way the installed packages differ from the pins: a different or missing version, a torch build other than the
    freeze's, or an export-only tool in the app's environment."""
    pins = pinned() if pins is None else pins
    out = []
    for name, version in sorted(pins.items()):
        found = installed(name)
        if found is None:
            out.append(f"{name} missing (pinned {version})")
            continue
        public, _, build = found.partition("+")
        if public != version:
            out.append(f"{name} {found} (pinned {version})")
        elif name in FREEZE_BUILD and build != FREEZE_BUILD[name]:
            out.append(f"{name} build {build or 'default'} (frozen with {FREEZE_BUILD[name]})")
    out += [f"{name} {installed(name)} installed (export tool: keep it in .venv-export)" for name in EXPORT_ONLY if installed(name) is not None]
    return out


def warning(pins=None, installed=installed_version):
    """One warning line for the app's start, or None when the environment is the pinned one (or there is no lock file)."""
    if pins is None and not LOCK.is_file():
        return None
    found = differences(pins, installed)
    if not found:
        return None
    return (f"Warning: this environment differs from {LOCK.name} ({len(found)}): " + "; ".join(found) +
            ". Scores may differ slightly from the frozen tests; see tools/setup_demo_machine.md.")
