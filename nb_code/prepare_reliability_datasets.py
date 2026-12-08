"""Download public official ETH3D archives with hashes; no private data upload."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time
import urllib.request


def aria2_command(url, temporary, connections, max_seconds):
    command = ['aria2c', '--continue=true', '--auto-file-renaming=false',
        '--allow-overwrite=true', '--file-allocation=none', '--summary-interval=0',
        '--console-log-level=error', '--max-tries=3', '--retry-wait=2', '--timeout=60',
        f'--max-connection-per-server={connections}', f'--split={connections}',
        f'--dir={temporary.parent}', f'--out={temporary.name}']
    if max_seconds:
        command.append(f'--stop={max_seconds}')
    return command+[url]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/data/genrecon_research/datasets"))
    parser.add_argument("--extract", action="store_true")
    parser.add_argument('--scenes', choices=['office','delivery_area'], nargs='+',default=['office','delivery_area'])
    parser.add_argument('--kinds',choices=['undistorted','depth','occlusion'],nargs='+',default=['undistorted','depth','occlusion'])
    parser.add_argument('--connections',type=int,default=4)
    parser.add_argument('--max-seconds',type=int,default=0,help='Per-file time budget; 0 is unlimited; partials remain resumable with aria2')
    args = parser.parse_args()
    if not 1 <= args.connections <= 8 or args.max_seconds < 0:
        parser.error('connections must be 1..8; max-seconds must be nonnegative')
    root = args.root / "eth3d"
    root.mkdir(parents=True, exist_ok=True)

    def download(name):
        target = root / name
        url = "https://www.eth3d.net/data/" + name
        result = {"file": name, "url": url, "status": "failed"}
        try:
            if not target.exists():
                temporary = target.with_suffix(".part")
                if shutil.which('aria2c'):
                    subprocess.run(aria2_command(url,temporary,args.connections,args.max_seconds),
                                   check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                    subprocess.run(['7z','t',str(temporary)],check=True,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
                    temporary.replace(target)
                else:
                    if args.max_seconds:
                        raise RuntimeError('Bounded resumable downloads require aria2c')
                    _download_urllib(url, temporary, target)
            digest = hashlib.sha256()
            with target.open("rb") as stream:
                for block in iter(lambda: stream.read(1048576), b""):
                    digest.update(block)
            subprocess.run(["7z", "t", str(target)], check=True, stdout=subprocess.DEVNULL)
            if args.extract:
                subprocess.run(["7z", "x", "-y", "-aos", f"-o{root / 'extracted'}", str(target)], check=True, stdout=subprocess.DEVNULL)
            result.update(status="verified", sha256=digest.hexdigest(), bytes=target.stat().st_size)
        except Exception as error:
            result["error"] = str(error)
            part = target.with_suffix('.part')
            if part.exists():
                result.update(status='partial',bytes=part.stat().st_size)
        print(json.dumps(result), flush=True)
        return result

    files = [f'{scene}_dslr_{kind}.7z' for scene in args.scenes for kind in args.kinds]
    with ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(download, files))
    manifest = {"source": "https://www.eth3d.net/datasets", "files": records,
        "other_sources": {"STRinGS-360": "https://drive.google.com/drive/folders/19hgxxiqQNRYgqhvVhgflq7GIZu-RgIN3",
                          "ScanNet++": "Registration/terms required; not automatically downloaded"}}
    (root / "download_manifest.json").write_text(json.dumps(manifest, indent=2)+"\n")
    if any(record["status"] != "verified" for record in records):
        raise SystemExit(1)


def _download_urllib(url, temporary, target):
    """Portable fallback; unlike aria2 this path restarts interrupted files."""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(url, timeout=60) as response, temporary.open("wb") as stream:
                expected = response.headers.get("Content-Length")
                while block := response.read(1024*1024):
                    stream.write(block)
            if expected and temporary.stat().st_size != int(expected):
                raise ValueError("download truncated")
            with temporary.open('rb') as header:
                magic = header.read(6)
            if magic != b"7z\xbc\xaf\x27\x1c":
                raise ValueError("not a 7z archive")
            temporary.replace(target)
            break
        except Exception:
            if attempt == 2:
                raise
            time.sleep(2)


if __name__ == "__main__":
    main()
