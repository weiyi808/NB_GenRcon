"""Keep conditioning diagnostics distinct from disjoint held-out evaluation."""


def evaluation_cameras(manifest, conditioning=False):
    cameras = manifest.get('input_cameras' if conditioning else 'test_cameras', [])
    names = [c['name'] for c in cameras]
    train = set(manifest['train'])
    if not names or len(set(names)) != len(names):
        raise ValueError('Nonempty unique evaluation cameras required')
    if conditioning:
        if not set(names) <= train:
            raise ValueError('Conditioning cameras must be declared training inputs')
    elif train & set(names):
        raise ValueError('Held-out cameras must be disjoint from training inputs')
    return cameras
