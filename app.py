import csv
import io
from datetime import datetime
from pathlib import Path
import os 

import joblib
import numpy as np
from flask import Flask, render_template, request, redirect, url_for, Response
from flask_sqlalchemy import SQLAlchemy

from export_for_colab import shorten   # same shortening the transformer was trained with
from train_nuse import clean           # same text cleaning Nuse was trained with

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///reviews.db'
db = SQLAlchemy(app)

BASE_DIR = Path(__file__).resolve().parent
TRANSFORMER_DIR = BASE_DIR / 'model' / 'nuse_transformer'   # Nuse v3
TFIDF_PATH = BASE_DIR / 'model' / 'nuse_model.joblib'       # Nuse v2 (fallback)
MAX_LEN = 320                                               # must match the Colab notebook


class Review(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    review_text = db.Column(db.Text, nullable=False)   # no length limit
    model_rating = db.Column(db.Float)                 # Nuse's rating, 0 to 10
    verdict = db.Column(db.String(20))                 # excellent / good / so-so / bad
    my_rating = db.Column(db.Float)                    # optional, your own rating
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


# ---------------------------------------------------------------- Nuse

_nuse = {'loaded': False, 'kind': None, 'model': None, 'tok': None}



def load_nuse():
    """Load Nuse from Hugging Face or the local model folder."""

    if _nuse['loaded']:
        return _nuse

    _nuse['loaded'] = True

    try:
        import torch
        from transformers import AutoTokenizer, AutoModelForSequenceClassification

        # Use Hugging Face when a repository is configured.
        model_source = os.getenv("NUSE_MODEL_REPO")

        # Otherwise, use the local model folder.
        if not model_source:
            model_source = str(TRANSFORMER_DIR)

        hf_token = os.getenv("HF_TOKEN")

        tok = AutoTokenizer.from_pretrained(
            model_source,
            token=hf_token
        )

        model = AutoModelForSequenceClassification.from_pretrained(
            model_source,
            token=hf_token
        )

        model.eval()

        _nuse.update(
            kind='transformer',
            model=model,
            tok=tok
        )

    except Exception as error:
        print(f'Could not load the transformer: {error}')

    if _nuse['kind'] is None and TFIDF_PATH.exists():
        _nuse.update(
            kind='tfidf',
            model=joblib.load(TFIDF_PATH)
        )

    print('Nuse is using:', _nuse['kind'] or 'no model (ratings are switched off)')

    return _nuse



def predict_stars(text):
    n = load_nuse()
    if n['kind'] == 'transformer':
        import torch
        enc = n['tok'](shorten(clean(text)), truncation=True,
                       max_length=MAX_LEN, return_tensors='pt')
        with torch.no_grad():
            value = n['model'](**enc).logits.squeeze().item()
        return float(np.clip(value * 2 + 3, 1, 5))
    if n['kind'] == 'tfidf':
        return float(np.clip(n['model'].predict([clean(text)])[0], 1, 5))
    return None


def verdict_for(rating):
    if rating >= 9:
        return 'excellent'
    if rating >= 7:
        return 'good'
    if rating >= 5:
        return 'so-so'
    return 'bad'


def analyze(text):
    stars = predict_stars(text)
    if stars is None:
        return None, None
    rating = round(stars * 2, 1)
    return rating, verdict_for(rating)


def parse_rating(value):
    try:
        rating = float(value)
        return rating if 0 <= rating <= 10 else None
    except (TypeError, ValueError):
        return None


def average(values):
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 1) if values else None


with app.app_context():
    db.create_all()


# ---------------------------------------------------------------- pages

@app.context_processor
def sidebar_data():
    reviews = Review.query.order_by(Review.created_at.desc()).all()
    return {'all_reviews': reviews, 'review_count': len(reviews)}


@app.route('/')
def home():
    reviews = Review.query.order_by(Review.created_at.desc()).all()
    gaps = [abs(r.model_rating - r.my_rating) for r in reviews
            if r.model_rating is not None and r.my_rating is not None]
    stats = {
        'count': len(reviews),
        'avg_mine': average([r.my_rating for r in reviews]),
        'avg_nuse': average([r.model_rating for r in reviews]),
        'compared': len(gaps),
        'avg_gap': average(gaps),
    }
    return render_template('home.html', recent=reviews[:5], stats=stats)


@app.route('/new')
def new_review():
    return render_template('form.html', review=None)


@app.route('/save', methods=['POST'])
def save_review():
    title = request.form.get('title', '').strip()
    text = request.form.get('review_text', '').strip()
    if not title or not text:
        return redirect(url_for('new_review'))

    rating, verdict = analyze(text)
    review = Review(
        title=title,
        review_text=text,
        model_rating=rating,
        verdict=verdict,
        my_rating=parse_rating(request.form.get('my_rating'))
    )
    db.session.add(review)
    db.session.commit()
    return redirect(url_for('view_review', review_id=review.id))


@app.route('/review/<int:review_id>')
def view_review(review_id):
    review = Review.query.get_or_404(review_id)
    return render_template('view.html', review=review)


@app.route('/review/<int:review_id>/edit', methods=['GET', 'POST'])
def edit_review(review_id):
    review = Review.query.get_or_404(review_id)
    if request.method == 'POST':
        title = request.form.get('title', '').strip()
        text = request.form.get('review_text', '').strip()
        if title and text:
            review.title = title
            review.review_text = text
            review.my_rating = parse_rating(request.form.get('my_rating'))
            review.model_rating, review.verdict = analyze(text)   # re-score on every save
            db.session.commit()
        return redirect(url_for('view_review', review_id=review.id))
    return render_template('form.html', review=review)


@app.route('/review/<int:review_id>/delete', methods=['POST'])
def delete_review(review_id):
    review = Review.query.get_or_404(review_id)
    db.session.delete(review)
    db.session.commit()
    return redirect(url_for('home'))


@app.route('/rescore', methods=['POST'])
def rescore():
    for r in Review.query.all():
        r.model_rating, r.verdict = analyze(r.review_text)
    db.session.commit()
    return redirect(url_for('home'))


@app.route('/export')
def export_csv():
    out = io.StringIO()
    writer = csv.writer(out)
    writer.writerow(['id', 'title', 'review_text', 'model_rating', 'verdict', 'my_rating', 'created_at'])
    for r in Review.query.order_by(Review.created_at).all():
        writer.writerow([r.id, r.title, r.review_text, r.model_rating,
                         r.verdict, r.my_rating, r.created_at])
    return Response(
        out.getvalue(),
        mimetype='text/csv',
        headers={'Content-Disposition': 'attachment; filename=reviews_backup.csv'}
    )


if __name__ == '__main__':
    app.run(debug=True)
