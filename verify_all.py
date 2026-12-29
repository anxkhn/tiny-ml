"""Audit all 64 standalone tiny-ml models for byte size, printable ASCII, and SHA-256."""
from pathlib import Path
import hashlib
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
MODELS_DIR = ROOT / "models"


def find_standalone(folder: Path) -> Path:
    cands = sorted(
        p for p in folder.glob("*.py")
        if p.name.endswith("_tiny.py")
        or p.name in ("cranmer.py", "speech_999b.py", "har_sub1kb.py")
    )
    if not cands:
        raise FileNotFoundError(f"No standalone model file found in {folder}")
    return cands[0]


def audit() -> None:
    folders = sorted(p for p in MODELS_DIR.iterdir() if p.is_dir())
    total_bytes = 0
    under_1kb = 0
    print(f"{'Model':<32} {'File':<24} {'Bytes':>6}  {'ASCII':<5} {'SHA256[:12]'}")
    print("-" * 82)
    for folder in folders:
        readme = folder / "README.md"
        assert readme.exists(), f"Missing README.md in {folder.name}"
        model_file = find_standalone(folder)
        raw = model_file.read_bytes()
        is_ascii = all(b in (9, 10, 13) or 32 <= b <= 126 for b in raw)
        assert is_ascii, f"Non-printable ASCII in {model_file}"
        assert len(raw) < 10_000, f"Exceeds 10 KB budget: {model_file} ({len(raw)} B)"
        total_bytes += len(raw)
        if len(raw) < 1000:
            under_1kb += 1
        digest = hashlib.sha256(raw).hexdigest()[:12]
        print(f"{folder.name:<32} {model_file.name:<24} {len(raw):>6}  {'OK':<5} {digest}")
    print("-" * 82)
    print(
        f"Verified {len(folders)} standalone models: "
        f"{total_bytes:,} bytes combined ({under_1kb}/{len(folders)} under 1,000 B)."
    )


def run_verifiers() -> None:
    folders = sorted(p for p in MODELS_DIR.iterdir() if p.is_dir())
    for folder in folders:
        verifier = folder / "verify.py"
        if not verifier.exists():
            continue
        print(f"\n=== {folder.name} ===")
        subprocess.run([sys.executable, str(verifier)], cwd=folder, check=True)


if __name__ == "__main__":
    audit()
    if "--run" in sys.argv:
        run_verifiers()
