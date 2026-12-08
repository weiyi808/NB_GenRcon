"""Relocate copied camera images without changing camera calibration."""
import argparse
import hashlib
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scene-dir", required=True, type=Path)
    args = parser.parse_args()
    root = args.scene_dir.resolve()
    destination = root / "cameras.json"
    original = root / "cameras.original.json"
    if not original.exists():
        original.write_bytes(destination.read_bytes())
    payload = json.loads(original.read_text())
    records = []
    for camera in payload["scene"]:
        source = camera["img_path"]
        path = root / "rgb" / Path(source).name
        if not path.is_file():
            raise FileNotFoundError(path)
        records.append({"original": source, "relocated": str(path),
                        "sha256": hashlib.sha256(path.read_bytes()).hexdigest()})
        camera["img_path"] = str(path)
    destination.write_text(json.dumps(payload, indent=2) + "\n")
    (root / "relocation_manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    print(f"Relocated {len(records)} camera paths; calibration unchanged")


if __name__ == "__main__":
    main()
