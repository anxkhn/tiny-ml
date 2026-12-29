"""Replay the site fixtures against the standalone files. Only NumPy is allowed."""
import builtins
from collections import Counter
import gzip
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
APP = Path(os.getenv('TINY_ML_APP', Path.home() / 'labs/labs.anaskhan.me/site/projects/tiny-ml/app'))
SAMPLES = APP / 'samples'
REQUIRED = {'bloodmnist-microscopy-cnn', 'breast-cancer-inequality', 'mushroom-poison-detector',
            'phishing-url-detector', 'prompt-injection-guard', 'sam-prompt-segmenter', 'spoken-digits-fsdd'}


def verify():
    models = json.loads((APP / 'models.json').read_bytes())
    assert len(models) == len({m['slug'] for m in models}) == 64
    assert {p.stem for p in SAMPLES.glob('*.json')} == {m['slug'] for m in models}
    aux = {'lora_base.npz': (SAMPLES / 'lora_base.npz').read_bytes()}
    assert aux['lora_base.npz'] == (ROOT / 'models/lora-rank6-adapter/base_model.npz').read_bytes()
    original = builtins.__import__
    numpy_allowed = False

    def restricted(name, *args, **kwargs):
        root = name.partition('.')[0]
        if root in {'scipy', 'torch', 'sklearn', 'gymnasium', 'PIL', 'pyarrow'} or (root == 'numpy' and not numpy_allowed):
            raise AssertionError(f'Unexpected import: {name}')
        return original(name, *args, **kwargs)

    widgets = Counter()
    count = raw = compressed = errors = 0
    builtins.__import__ = restricted
    try:
        ns = {}
        exec((APP / 'adapters.py').read_bytes(), ns)
        for m in models:
            slug = m['slug']
            code = (ROOT / 'models' / slug / m['file']).read_bytes().decode('ascii')
            assert code == m['code'] and len(code) == m['bytes'], slug
            blob = (SAMPLES / (slug+'.json')).read_bytes()
            raw += len(blob)
            compressed += len(gzip.compress(blob))
            pack = json.loads(blob)
            assert pack['slug'] == slug and pack['question'].islower() and pack['plain']
            assert slug not in REQUIRED or pack['disclaimer']
            assert set(pack['attribution']) == {'dataset', 'source', 'url', 'paper', 'license'}
            widgets[pack['ui']] += 1
            numpy_allowed = pack['numpy']
            samples = pack['samples']
            assert 5 <= len(samples) <= 8 and len({s['id'] for s in samples}) == len(samples), slug
            for sample in samples:
                expected = sample.pop('saved_output')
                actual = ns['run_model'](slug, code, sample, aux)
                assert actual['headline'] and isinstance(actual['detail'], str)
                assert json.dumps(actual, allow_nan=False, sort_keys=True) == json.dumps(expected, allow_nan=False, sort_keys=True), (slug, sample['id'])
                count += 1
                errors += actual.get('match_truth') is False
    finally:
        builtins.__import__ = original
    assert set(widgets) == set('text word_picker draw image_gallery image_compare animate sliders signal'.split())
    print(f'{sum(widgets.values())}/64 PASS, {count} samples, {errors} incorrect predictions')
    print(f'JSON: {raw:,} bytes raw, {compressed:,} bytes gzipped per file (sum)')
    print(f'Directory: {sum(p.stat().st_size for p in SAMPLES.iterdir() if p.is_file()):,} bytes')
    print(dict(sorted(widgets.items())))


if __name__ == '__main__':
    verify()
