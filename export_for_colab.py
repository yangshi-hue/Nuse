"""
Exports the reviews for training Nuse's transformer on Google Colab.

It recreates the same sample and the same 80/20 split that train_nuse.py used,
then checks the test reviews match data/nuse_test_set.json exactly. That check is
what keeps the comparison between the word-counting model and the transformer fair.

Run it from the book-reviewer folder:   python export_for_colab.py
Output: data/nuse_colab_data.json.gz    (upload this file to Colab)
"""
import gzip
import json
from pathlib import Path

import numpy as np
from sklearn.model_selection import train_test_split

import train_nuse as nuse

HEAD_CHARS = 650    # the transformer reads a limited amount of text, so keep the start...
TAIL_CHARS = 650    # ...and the end of long reviews (the verdict is often in the last lines)


def shorten(text):
    if len(text) <= HEAD_CHARS + TAIL_CHARS + 20:
        return text
    return text[:HEAD_CHARS].rstrip() + ' ... ' + text[-TAIL_CHARS:].lstrip()


def main():
    test_path = Path('data/nuse_test_set.json')
    if not test_path.exists():
        print('data/nuse_test_set.json not found. Run train_nuse.py first.')
        return

    print('Recreating the same review sample as train_nuse.py (as slow as the reading step of training)...')
    texts, y, sources, n = nuse.load_all()
    strata = np.array([f'{s}-{int(r)}' for s, r in zip(sources, y)])
    X_train, X_test, y_train, y_test, src_train, src_test = train_test_split(
        texts, y, sources, test_size=0.2, random_state=42, stratify=strata)

    saved = json.loads(test_path.read_text(encoding='utf-8'))
    same = (list(X_test) == saved['texts']
            and y_test.tolist() == saved['stars']
            and src_test.tolist() == saved['sources'])
    if not same:
        print('\nThe recreated test set does NOT match data/nuse_test_set.json.')
        print('This usually means the data files or train_nuse.py changed since the last training run.')
        print('Run train_nuse.py again, then run this script again. Nothing was exported.')
        return
    print('Test set matches the one saved by train_nuse.py.')

    out = {
        'train': {'texts': [shorten(t) for t in X_train],
                  'stars': y_train.tolist(),
                  'sources': src_train.tolist()},
        'test': {'texts': [shorten(t) for t in X_test],
                 'stars': y_test.tolist(),
                 'sources': src_test.tolist()},
    }
    Path('data').mkdir(exist_ok=True)
    with gzip.open('data/nuse_colab_data.json.gz', 'wt', encoding='utf-8') as f:
        json.dump(out, f)

    size_mb = Path('data/nuse_colab_data.json.gz').stat().st_size / 1e6
    print(f'\nExported {len(X_train)} training and {len(X_test)} test reviews')
    print(f'Saved data/nuse_colab_data.json.gz ({size_mb:.0f} MB). Upload this file in the Colab notebook.')


if __name__ == '__main__':
    main()
