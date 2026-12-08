"""Fetch bounded, uniformly spaced STRinGS-360 subsets from the official link."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import gdown


URL = 'https://drive.google.com/drive/folders/19hgxxiqQNRYgqhvVhgflq7GIZu-RgIN3'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('/data/genrecon_research/datasets/strings360'))
    parser.add_argument('--scenes', nargs='+', default=['books', 'extinguisher'])
    parser.add_argument('--max-images', type=int, default=24, help='0 downloads all images')
    args = parser.parse_args()
    if args.max_images < 0:
        parser.error('max-images must be nonnegative')
    args.root.mkdir(parents=True, exist_ok=True)
    files = gdown.download_folder(URL, skip_download=True, quiet=True)
    if not files:
        raise RuntimeError('Official Drive listing is unavailable')
    selected = []
    for scene in args.scenes:
        images = sorted([f for f in files if f.path.startswith(scene+'/images/')], key=lambda f:f.path)
        if not images:
            raise ValueError(f'No images for scene {scene}')
        if args.max_images and len(images) > args.max_images:
            images = [images[round(i*(len(images)-1)/(args.max_images-1))]
                      for i in range(args.max_images)] if args.max_images > 1 else images[:1]
        selected.extend(images)
        selected.extend(f for f in files if f.path.startswith(scene+'/sparse/') and f.path.endswith('.bin'))

    def fetch(item):
        target = args.root / item.path
        target.parent.mkdir(parents=True, exist_ok=True)
        record = {'path': item.path, 'id': item.id, 'status': 'failed'}
        try:
            if not target.exists():
                part = target.with_suffix(target.suffix+'.part')
                downloaded = gdown.download(id=item.id, output=str(part), quiet=True)
                if not downloaded:
                    raise RuntimeError('Drive download unavailable')
                part.replace(target)
            digest = hashlib.sha256()
            with target.open('rb') as stream:
                for block in iter(lambda: stream.read(1048576), b''):
                    digest.update(block)
            record.update(status='downloaded', bytes=target.stat().st_size, sha256=digest.hexdigest())
        except Exception as error:
            record['error'] = str(error)
        print(f"{record['status']}: {item.path}", flush=True)
        return record

    with ThreadPoolExecutor(max_workers=3) as pool:
        records = list(pool.map(fetch, selected))
    manifest = {'source': URL, 'scenes': args.scenes, 'max_images': args.max_images,
        'scope': 'Pilot image subset plus full sparse models; not the complete benchmark', 'files': records}
    (args.root/'download_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    if any(r['status'] != 'downloaded' for r in records):
        raise SystemExit(1)


if __name__ == '__main__':
    main()
