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

DATA_FILES = ['data/goodreads_reviews_comics_graphic.json.gz']
PER_STAR = 15000     # max reviews kept per star level
MIN_WORDS = 15       # skip very short reviews
random.seed(42)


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


def load_sample():
    """Reads the whole file once, keeping a random sample per star level."""
    keep = {s: [] for s in range(1, 6)}
    seen = {s: 0 for s in range(1, 6)}
    for path in DATA_FILES:
        with gzip.open(path, 'rt', encoding='utf-8') as f:
            for line in f:
                d = json.loads(line)
                star = d.get('rating', 0)
                if star not in keep:          # skips ratings outside 1-5
                    continue
                text = clean(d.get('review_text', ''))
                if len(text.split()) < MIN_WORDS or not looks_english(text):
                    continue
                seen[star] += 1
                if len(keep[star]) < PER_STAR:
                    keep[star].append(text)
                else:
                    j = random.randrange(seen[star])
                    if j < PER_STAR:
                        keep[star][j] = text

    # balance: same number of reviews for every star level
    n = min(len(v) for v in keep.values())
    texts, stars = [], []
    for s, items in keep.items():
        random.shuffle(items)
        texts += items[:n]
        stars += [s] * n
    return texts, np.array(stars, dtype=float), n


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
    print('Loading and sampling reviews (this can take a minute)...')
    texts, y, n = load_sample()
    print(f'Using {len(texts)} reviews, {n} per star level')

    X_train, X_test, y_train, y_test = train_test_split(
        texts, y, test_size=0.2, random_state=42, stratify=y)

    # baseline: always guess the average star rating
    base_pred = np.full(len(y_test), y_train.mean())

    print('Training Nuse...')
    model = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=3,
                        max_features=300000, sublinear_tf=True),
        Ridge(alpha=1.0),
    )
    model.fit(X_train, y_train)
    pred = np.clip(model.predict(X_test), 1, 5)

    print()
    base_metrics = report('Baseline', y_test, base_pred)
    nuse_metrics = report('Nuse', y_test, pred)

    print('\nQuick sanity check (rating out of 10):')
    samples = [
        "Absolutely loved it. Beautiful writing and I could not put it down.",
        "Boring, predictable and a complete waste of time. I nearly quit halfway.",
        "It was fine. Some good parts but the middle dragged a lot.",
    ]
    for s in samples:
        score = float(np.clip(model.predict([clean(s)])[0], 1, 5)) * 2
        print(f'  {score:4.1f}  {s}')

    Path('model').mkdir(exist_ok=True)
    joblib.dump(model, 'model/nuse_model.joblib')
    with open('model/metrics.json', 'w') as f:
        json.dump({'reviews_used': len(texts), 'baseline': base_metrics,
                   'nuse': nuse_metrics}, f, indent=2)
    print('\nSaved model/nuse_model.joblib and model/metrics.json')


if __name__ == '__main__':
    main()