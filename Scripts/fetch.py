"""Download the model weights and CC0 studio assets that are too big for git.

    python Scripts/fetch.py            # everything (about 1.1 GB)
    python Scripts/fetch.py --assets   # only the Poly Haven studio assets (about 90 MB)
    python Scripts/fetch.py --models   # only the matting weights
"""
import argparse
import json
import subprocess
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / 'Studio' / 'Assets'
MODELS = ROOT / 'Models'

MODEL_IDS = ('potted_plant_01 potted_plant_02 potted_plant_04 mid_century_lounge_chair '
             'ceramic_vase_02 ceramic_vase_04 filmstrip_projector_8mm vintage_video_camera').split()
TEXTURE_IDS = 'walnut_veneer oak_veneer_01 white_plaster_rough_02'.split()
HDRI_IDS = 'arboretum misty_pines'.split()

HF = 'https://huggingface.co/{}/resolve/main/{}'
WEIGHTS = {
    'BiRefNet-HR-Matting': ('ZhengPeng7/BiRefNet_HR-matting',
                            ['BiRefNet_config.py', 'birefnet.py', 'config.json', 'model.safetensors']),
    'vitmatte-b-d646': ('hustvl/vitmatte-base-distinctions-646',
                        ['config.json', 'model.safetensors', 'preprocessor_config.json']),
}
SAM2_CKPT = 'https://dl.fbaipublicfiles.com/segment_anything_2/092824/sam2.1_hiera_small.pt'
SAM2_REPO = 'https://github.com/facebookresearch/sam2'


def download(url, path, size=None):
    if path.exists() and (size is None or path.stat().st_size == size):
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(path.name + '.part')
    subprocess.run(['curl', '-fsSL', '--retry', '3', '-A', 'depthstage-fetch', '-o', str(part), url], check=True)
    if size is not None and part.stat().st_size != size:
        raise RuntimeError(f'{path.name}: expected {size} bytes, got {part.stat().st_size}')
    part.replace(path)
    print('  ', path.relative_to(ROOT), flush=True)


def polyhaven(asset):
    req = urllib.request.Request(f'https://api.polyhaven.com/files/{asset}', headers={'User-Agent': 'depthstage-fetch'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)


def fetch_assets():
    for name in MODEL_IDS + TEXTURE_IDS + HDRI_IDS:
        info, folder = polyhaven(name), ASSETS / name
        if name in MODEL_IDS:
            gltf = info['gltf']['1k']['gltf']
            files = {f'{name}.gltf': gltf, **gltf['include']}
        elif name in HDRI_IDS:
            files = {f'{name}.hdr': info['hdri']['4k']['hdr']}
        else:
            files = {}
            for key in ('Diffuse', 'diff', 'nor_gl', 'rough'):
                if key in info:
                    kinds = info[key]['2k']
                    ext = 'jpg' if 'jpg' in kinds else next(iter(kinds))
                    files[f'{key}.{ext}'] = kinds[ext]
        for rel, meta in files.items():
            target = (folder / rel).resolve()
            if not target.is_relative_to(folder.resolve()):
                raise RuntimeError(f'Unexpected path in {name}: {rel}')
            download(meta['url'], target, meta['size'])


def fetch_models():
    for folder, (repo, files) in WEIGHTS.items():
        for f in files:
            download(HF.format(repo, f), MODELS / folder / f)
    download(SAM2_CKPT, MODELS / SAM2_CKPT.rsplit('/', 1)[1])
    if not (MODELS / 'sam2').exists():
        checkout = MODELS / '_sam2_repo'
        subprocess.run(['git', 'clone', '--depth', '1', SAM2_REPO, str(checkout)], check=True)
        (checkout / 'sam2').rename(MODELS / 'sam2')
        print('   Models/sam2')


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--assets', action='store_true')
    p.add_argument('--models', action='store_true')
    a = p.parse_args()
    if a.assets or not a.models:
        fetch_assets()
    if a.models or not a.assets:
        fetch_models()
