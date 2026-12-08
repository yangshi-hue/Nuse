# Nuse

A private book-review journal with a small machine learning model that reads each review and rates it.

I read a lot of books and forget what I thought of them. Nuse is where I log my reviews, and the model (also called Nuse) gives its own rating from my words alone. Next to every review it shows my rating, Nuse's rating, and how far apart we are, so I can watch Nuse get closer to my taste over time.

<!-- Add a screenshot here: ![Nuse screenshot](docs/screenshot.png) -->

## Features

- Write reviews of any length. Nothing is saved until you press Save
- Nuse rates each saved review from 0 to 10 and gives a verdict: excellent, good, so-so, or bad
- Optional "my rating" field, with a closeness line comparing it to Nuse's rating
- Sidebar list of every reviewed book with a running count
- Open, edit (Nuse re-rates on save), or delete any review
- Unsaved drafts survive an accidental page refresh
- CSV export for backups
- All data stays on my own computer

## How Nuse works

1. **Data:** about 44,000 English Goodreads reviews of comics and graphic novels, with star ratings from 1 to 5, balanced so each star level has the same number of reviews (8,872 each)
2. **Cleaning:** removes line breaks, very short reviews, and mostly non-English reviews. It also deletes phrases where reviewers state their own rating ("4 stars", "8/10", "two out of five"), so the model cannot read the answer from the text
3. **Features:** TF-IDF over single words and two-word phrases (about 200,000 features)
4. **Model:** Ridge regression, which learns a weight for each word and phrase and predicts a star rating. Predictions are limited to 1 to 5 stars and doubled to give a 0 to 10 rating
5. **Evaluation:** trained on 80% of the reviews and tested on a held-out 20% with the same star mix

### Results

Test set of 8,872 reviews the model never saw during training:

| | Baseline (always guess the average) | Nuse |
|---|---|---|
| Average error | 1.20 stars (2.4 / 10) | **0.77 stars (1.5 / 10)** |
| Predictions within 1 star | 60.0% | **69.1%** |
| Correlation with true rating | 0.00 | **0.74** |

Nuse's average error is about 36% lower than the baseline.

`inspect_nuse.py` prints the words and phrases the model learned to treat as positive or negative. The strongest negative clues are "boring", "terrible", and "worst", and the strongest positive clues are "amazing", "great", and "beautiful".

## Limitations

- **One genre:** Nuse has only seen comics and graphic novel reviews. It is likely weaker on classic literature and other genres
- **No sense of context:** it counts word clues, so "not bad" is penalized for the word "not", and a review that starts with high hopes and ends in disappointment can score higher than it should
- **Dark subjects:** words such as "rape" lower the rating, because reviewers often use them when criticizing a book, even though a serious book on a hard topic can deserve a high rating
- **Short reviews:** a one or two sentence review gives the model few clues, so its guess is less reliable
- **Balanced test set:** real reviews bunch up at 4 and 5 stars, so these numbers do not predict performance on every kind of review
- **Rating range:** one star maps to 2/10, so Nuse never rates below 2

## Planned improvements

- Train on more genres
- Compare against a transformer model that reads whole sentences
- A report page showing how close Nuse is to my own ratings over time
- Use my own ratings to adjust the model to my taste

## Tech stack

Python, Flask, SQLAlchemy with SQLite, scikit-learn, NumPy, joblib, plain HTML and CSS.

## Project structure

```
app.py              Flask app: pages, database, and Nuse predictions
train_nuse.py       Loads the dataset, trains and evaluates the model
inspect_nuse.py     Prints the words the model learned to rely on
templates/          HTML pages
static/             CSS
requirements.txt    Python packages
data/               Dataset files (not in the repository)
model/              Trained model and metrics (model file not in the repository)
instance/           My saved reviews, kept on my computer only
```

## Run it

```bash
git clone <this-repository-url>
cd <repository-folder>
python -m venv venv
venv\Scripts\activate          # Windows. On macOS/Linux: source venv/bin/activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000. The app works without a trained model, but ratings will show as "not rated yet" until you train one.

### Train the model

1. Download `goodreads_reviews_comics_graphic.json.gz` from the UCSD Goodreads dataset and place it in a `data/` folder, without unzipping it
2. Run:
   ```bash
   python train_nuse.py
   ```
   This takes a few minutes and creates `model/nuse_model.joblib`
3. Optionally run `python inspect_nuse.py` to see what the model learned
4. Restart the app. In the sidebar, "Re-rate all with Nuse" rates reviews saved earlier

## Privacy

My reviews are stored in a local SQLite database inside `instance/`, which is excluded from Git. Only the code is published.

## Data and credits

Training data comes from the UCSD Book Graph (Goodreads reviews). The authors released it for academic use only and ask that it not be redistributed, so the data files are not included in this repository. If you use the dataset, please cite:

- Mengting Wan and Julian McAuley. "Item Recommendation on Monotonic Behavior Chains." RecSys 2018.
- Mengting Wan, Rishabh Misra, Ndapa Nakashole, and Julian McAuley. "Fine-Grained Spoiler Detection from Large-Scale Review Corpora." ACL 2019.
