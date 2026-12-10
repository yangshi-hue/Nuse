import gzip
import json
import random
import re
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline

DATA_FILES = {
    'comics': 'data/goodreads_reviews_comics_graphic.json.gz',
    'fantasy': 'data/goodreads_reviews_fantasy_paranormal.json.gz',
}
PER_STAR_PER_FILE = 12000     # max reviews kept per star level, from each file
MIN_WORDS = 15                # skip very short reviews
RESERVOIR = int(PER_STAR_PER_FILE * 1.5)   # sample extra, since some get filtered out
rng = random.Random(42)

NUM = r'(?:\d+(?:\.\d+)?|one|two|three|four|five|six|seven|eight|nine|ten)'


def clean(text):
    text = text.replace('\n', ' ')
    # remove phrases that give the answer away: "2.5 out of 5", "8/10", "four stars", "5-star"
    text = re.sub(rf'\b{NUM}\s*(?:/|out of)\s*(?:5|10|five|ten)\b', ' ', text, flags=re.I)
    text = re.sub(rf'\b{NUM}[\s-]*stars?\b', ' ', text, flags=re.I)
    return re.sub(r'\s+', ' ', text).strip()


def looks_english(text):
    # rough filter: mostly plain ASCII characters
    return sum(c.isascii() for c in text) / max(len(text), 1) > 0.97


def sample_file(path):
    """Reads one file once and returns a random, cleaned sample for each star level."""
    reservoirs = {s: [] for s in range(1, 6)}
    seen = {s: 0 for s in range(1, 6)}
    with gzip.open(path, 'rt', encoding='utf-8') as f:
        for i, line in enumerate(f, 1):
            d = json.loads(line)
            star = d.get('rating', 0)
            text = d.get('review_text', '')
            if star not in reservoirs or len(text) < 80:
                continue
            seen[star] += 1
            if len(reservoirs[star]) < RESERVOIR:
                reservoirs[star].append(text)
            else:
                j = rng.randrange(seen[star])
                if j < RESERVOIR:
                    reservoirs[star][j] = text
            if i % 500000 == 0:
                print(f'  ...read {i:,} lines')

    kept = {}
    for star, items in reservoirs.items():
        cleaned = []
        for t in items:
            t = clean(t)
            if len(t.split()) >= MIN_WORDS and looks_english(t):
                cleaned.append(t)
        rng.shuffle(cleaned)
        kept[star] = cleaned[:PER_STAR_PER_FILE]
    return kept


def load_all():
    by_star = {s: [] for s in range(1, 6)}      # star -> list of (text, source)
    for name, path in DATA_FILES.items():
        if not Path(path).exists():
            print(f'Skipping {name}: {path} not found')
            continue
        print(f'Reading {name}...')
        kept = sample_file(path)
        for star, items in kept.items():
            by_star[star] += [(t, name) for t in items]

    # balance: same number of reviews for every star level
    n = min(len(v) for v in by_star.values())
    texts, stars, sources = [], [], []
    for star, items in by_star.items():
        rng.shuffle(items)
        for t, name in items[:n]:
            texts.append(t)
            stars.append(star)
            sources.append(name)
    return texts, np.array(stars, dtype=float), np.array(sources), n


def report(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    within1 = np.mean(np.abs(y_true - y_pred) <= 1 + 1e-9)
    corr = np.corrcoef(y_true, y_pred)[0, 1] if np.std(y_pred) > 0 else 0.0
    print(f'{name:9s} MAE {mae:.3f} stars ({mae * 2:.2f} on the 10-point scale) | '
          f'within 1 star: {within1:.1%} | correlation: {corr:.3f}')
    return {'mae_stars': round(float(mae), 4),
            'within_1_star': round(float(within1), 4),
            'correlation': round(float(corr), 4)}


def main():
    print('Loading and sampling reviews (this can take several minutes)...')
    texts, y, sources, n = load_all()
    print(f'\nUsing {len(texts)} reviews, {n} per star level')
    for name in sorted(set(sources)):
        print(f'  {name}: {int(np.sum(sources == name))} reviews')

    strata = np.array([f'{s}-{int(r)}' for s, r in zip(sources, y)])
    X_train, X_test, y_train, y_test, src_train, src_test = train_test_split(
        texts, y, sources, test_size=0.2, random_state=42, stratify=strata)

    # baseline: always guess the average star rating
    # (rounded, because the average can land a hair off 3.0 and tip the 1-star boundary cases)
    base_pred = np.full(len(y_test), round(float(y_train.mean()), 1))

    print('\nTraining Nuse (this can take a few minutes)...')
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3,
                        max_features=300000, sublinear_tf=True),
        Ridge(alpha=1.0),
    )
    model.fit(X_train, y_train)
    pred = np.clip(model.predict(X_test), 1, 5)

    print('\n=== All test reviews ===')
    results = {'reviews_used': len(texts), 'overall': {}, 'by_source': {}}
    results['overall']['baseline'] = report('Baseline', y_test, base_pred)
    results['overall']['nuse'] = report('Nuse', y_test, pred)

    for name in sorted(set(src_test)):
        mask = src_test == name
        print(f'\n=== {name} reviews only ===')
        results['by_source'][name] = {
            'baseline': report('Baseline', y_test[mask], base_pred[mask]),
            'nuse': report('Nuse', y_test[mask], pred[mask]),
        }

    print('\nQuick sanity check (rating out of 10):')
    samples = [
        "Absolutely loved it. Beautiful writing and I could not put it down.",
        "Boring, predictable and a complete waste of time. I nearly quit halfway.",
        "It was fine. Some good parts but the middle dragged a lot.",
    ]
    for s in samples:
        score = float(np.clip(model.predict([clean(s)])[0], 1, 5)) * 2
        print(f'  {score:4.1f}  {s}')

    # save the test reviews so every future model is scored on exactly the same ones
    Path('data').mkdir(exist_ok=True)
    with open('data/nuse_test_set.json', 'w', encoding='utf-8') as f:
        json.dump({'texts': list(X_test), 'stars': y_test.tolist(),
                   'sources': src_test.tolist()}, f)

    Path('model').mkdir(exist_ok=True)
    joblib.dump(model, 'model/nuse_model.joblib')
    with open('model/metrics.json', 'w') as f:
        json.dump(results, f, indent=2)
    print('\nSaved model/nuse_model.joblib, model/metrics.json and data/nuse_test_set.json')


if __name__ == '__main__':
    main()
