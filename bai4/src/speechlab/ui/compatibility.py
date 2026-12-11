"""Verify frozen inference inputs against an external, reviewed profile."""
import hashlib
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import platform

CORE = ("audio", "dataset", "preprocessing", "features", "robust_features",
        "model", "persistence", "evaluation", "io")
PACKAGES = ("numpy", "scipy", "hmmlearn", "scikit-learn", "soundfile")
SOURCE = Path(__file__).resolve().parents[1]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory(path):
    return {p.relative_to(path).as_posix(): digest(p)
            for p in sorted(path.rglob("*")) if p.is_file()}


def environment():
    result = {"python": platform.python_version(), "implementation": platform.python_implementation(),
              "system": platform.system(), "machine": platform.machine()}
    for name in PACKAGES:
        try:
            result[name] = version(name)
        except PackageNotFoundError:
            result[name] = None
    return result


def fingerprints(source=SOURCE):
    return {name: digest(source / f"{name}.py") for name in CORE}


def check(bundle, profile, *, source=SOURCE):
    bundle, profile = Path(bundle), Path(profile)
    current = environment()
    issues = []
    try:
        manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
        model_id = manifest["model_id"]
        if not isinstance(model_id, str):
            raise ValueError("Invalid model ID")
        actual = inventory(bundle)
        if not profile.is_file():
            return {"status": "Warning", "issues": ["Chưa có hồ sơ compatibility"], "environment": current}
        expected = json.loads(profile.read_text(encoding="utf-8"))
        if expected["schema"] != 1:
            raise ValueError("Unknown compatibility profile schema")
        known = expected["bundles"].get(model_id)
        if known is not None and known != actual:
            issues.append("Checksum bundle/manifest khác hồ sơ")
        if expected["source"] != fingerprints(source):
            issues.append("Fingerprint mã nhận dạng khác hồ sơ")
        differences = [key for key, value in current.items() if expected["environment"][key] != value]
        if differences:
            issues.append("Môi trường khác hồ sơ: " + ", ".join(differences))
        if issues:
            status = "Incompatible"
        elif known is None:
            status, issues = "Warning", ["Bundle chưa có trong hồ sơ"]
        else:
            status = "Compatible"
    except (OSError, ValueError, TypeError, KeyError, AttributeError) as exc:
        status, issues = "Incompatible", [f"Không xác minh được: {exc}"]
    return {"status": status, "issues": issues, "environment": current}
