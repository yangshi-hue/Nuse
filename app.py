from pathlib import Path
import joblib
import numpy as np
from train_nuse import clean
import csv
import io
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, Response
from flask_sqlalchemy import SQLAlchemy

app = Flask(__name__)
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///reviews.db'
db = SQLAlchemy(app)
BASE_DIR = Path(__file__).resolve().parent
MODEL_PATH = BASE_DIR / 'model' / 'nuse_model.joblib'
nuse_model = joblib.load(MODEL_PATH) if MODEL_PATH.exists() else None


class Review(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    title = db.Column(db.String(200), nullable=False)
    review_text = db.Column(db.Text, nullable=False)   # no length limit
    model_rating = db.Column(db.Float)                 # filled by the model in Stage 3
    verdict = db.Column(db.String(20))                 # excellent / good / so-so / bad
    my_rating = db.Column(db.Float)                    # optional, your own rating
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
    updated_at = db.Column(db.DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)


def verdict_for(rating):
    if rating >= 9:
        return 'excellent'
    if rating >= 7:
        return 'good'
    if rating >= 5:
        return 'so-so'
    return 'bad'


def analyze(text):
    if nuse_model is None:
        return None, None
    stars = float(np.clip(nuse_model.predict([clean(text)])[0], 1, 5))
    rating = round(stars * 2, 1)
    return rating, verdict_for(rating)


def parse_rating(value):
    try:
        rating = float(value)
        return rating if 0 <= rating <= 10 else None
    except (TypeError, ValueError):
        return None


with app.app_context():
    db.create_all()


@app.context_processor
def sidebar_data():
    reviews = Review.query.order_by(Review.created_at.desc()).all()
    return {'all_reviews': reviews, 'review_count': len(reviews)}


@app.route('/')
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
    return redirect(url_for('new_review'))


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
@app.route('/rescore', methods=['POST'])
def rescore():
    for r in Review.query.all():
        r.model_rating, r.verdict = analyze(r.review_text)
    db.session.commit()
    return redirect(url_for('new_review'))

if __name__ == '__main__':
    app.run(debug=True)