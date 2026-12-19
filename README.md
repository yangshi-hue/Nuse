# Nuse

A private book-review journal with a machine learning model that reads each review and rates it.

I read a lot of books and forget what I thought of them. Nuse is where I log my reviews, and the model (also called Nuse) gives its own rating from my words alone. Next to every review it shows my rating, Nuse's rating, and how far apart we are, so I can watch Nuse get closer to my taste over time.

![Home page](docs/home.png)

![A review rated by Nuse, compared with my own rating](docs/result.png)

## Results

Three versions of Nuse were tested on the same held-out set of about 21,000 Goodreads reviews, which none of them saw during training. The test set is balanced across star ratings.

| | Always guess the average | Nuse v1 | Nuse v2 | **Nuse v3** |
|---|---|---|---|---|
| Method | no model | word counts (TF-IDF) + Ridge regression | same, more data | **fine-tuned DistilBERT** |
| Training data | n/a | comics reviews | comics + fantasy reviews | comics + fantasy reviews |
| Average error | 1.20 stars | see note | 0.72 stars | **0.57 stars** |
| Within 1 star of the true rating | 60.0% | see note | 73.1% | **85.0%** |
| Correlation with true rating | 0.00 | see note | 0.77 | **0.84** |

On the 10-point scale used in the app, v3's typical miss is about 1.1 points, compared with 2.4 points for always guessing the average.

By genre (same test set, error in stars):

| | Always guess the average | Nuse v2 | **Nuse v3** |
|---|---|---|---|
| Comics | 1.18 | 0.75 | **0.59** |
| Fantasy | 1.22 | 0.69 | **0.55** |

Note on v1: it was trained and tested on comics reviews only, so its test set differs from the later versions and the numbers are not directly comparable. On its own test set it reduced the error from 1.20 to 0.77 stars. It is kept in the history as a record of where the project started.

## What changed between versions

- **v1 to v2:** more data from a second genre. The error relative to guessing the average stayed about the same on comics (about 36% lower), and it dropped about 43% on fantasy. More data of the same kind gave only modest gains, because a word-counting model hits a ceiling
- **v2 to v3:** replaced word counting with a transformer that reads whole sentences. The error dropped another 21% on the same test set, in both genres. It handles cases that fooled v2, such as a review that says "I expected it to be good" before explaining why it was boring

## How Nuse works

1. **Data:** roughly 104,000 English Goodreads reviews of comics and fantasy books, each with a 1 to 5 star rating, balanced so every star level has the same number of reviews. An 80/20 split keeps a fixed test set, saved so every version is scored on exactly the same reviews
2. **Cleaning:** removes line breaks, very short and mostly non-English reviews, and phrases where reviewers state their own rating ("4 stars", "8/10", "two out of five"), so the model cannot read the answer from the text
3. **Nuse v2:** TF-IDF over single words and two-word phrases (about 200,000 features) feeding a Ridge regression
4. **Nuse v3:** DistilBERT (`distilbert-base-uncased`) with a regression head, fine-tuned for 2 epochs on a free Google Colab GPU with mean squared error loss. A small slice of the training reviews is held back to monitor progress, and the test set is only used once at the end
5. **Rating:** the model predicts stars from 1 to 5, limited to that range and doubled to give a 0 to 10 rating. The verdict is derived from the rating: 9 and above is excellent, 7 to 9 is good, 5 to 7 is so-so, and below 5 is bad

## Features

- Write reviews of any length. Nothing is saved until you press Save
- Nuse rates each saved review from 0 to 10 and gives a verdict
- Optional "my rating" field, with a closeness line comparing it to Nuse's rating
- Sidebar list of every reviewed book with a running count
- Open, edit (Nuse re-rates on save), or delete any review, and re-rate everything after the model changes
- Unsaved drafts survive an accidental page refresh
- CSV export for backups
- All data stays on my own computer

## Limitations

- **Two genres:** Nuse has only learned from comics and fantasy reviews. It is likely weaker on classic literature and other genres
- **Not yet measured on my own writing at scale:** the Goodreads results show how well Nuse predicts general readers' ratings. How close it gets to my own ratings is still being measured as I log more reviews, and a handful of examples is not enough to say
- **Long reviews:** the transformer reads about the first 650 and last 650 characters of a review (up to 320 tokens), because it can only handle a limited length. Nuse v2 read the full text
- **Balanced test set:** real reviews bunch up at 4 and 5 stars, so these numbers do not predict performance on every kind of review
- **Dark subjects:** the word-counting version learned to treat words like "rape" as negative, because reviewers use them when criticizing a book, even though a serious book on a hard topic can deserve a high rating. The transformer may still be affected, and I have not tested this yet
- **Rating range:** one star maps to 2/10, so Nuse never rates below 2

## Planned improvements

- A report page showing how close Nuse is to my own ratings over time
- Train on more genres, including classics
- Use my own ratings to calibrate Nuse to my taste
- Interface polish

## Tech stack

Python, Flask, SQLAlchemy with SQLite, scikit-learn, PyTorch, Hugging Face Transformers, NumPy, joblib, Google Colab for GPU training, plain HTML and CSS.

## Project structure

```
app.py                         Flask app: pages, database, and Nuse predictions
train_nuse.py                  Loads the dataset, trains and evaluates Nuse v2
inspect_nuse.py                Prints the words Nuse v2 learned to rely on
export_for_colab.py            Exports the training and test reviews for Colab
notebooks/
  nuse_transformer_colab.ipynb Fine-tunes the transformer and compares it with v2
templates/                     HTML pages
static/                        CSS
requirements.txt               Python packages
data/                          Dataset and exported files (not in the repository)
model/                         Trained models (large files not in the repository)
instance/                      My saved reviews, kept on my computer only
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

Open http://127.0.0.1:5000. On the first rating, the app loads the best model it can find and prints which one it uses in the terminal: the transformer from `model/nuse_transformer`, otherwise the v2 model from `model/nuse_model.joblib`. With neither, the app still works but ratings are switched off.

### Train the models

The trained models are not in the repository, so they need to be rebuilt:

1. Download `goodreads_reviews_comics_graphic.json.gz` and `goodreads_reviews_fantasy_paranormal.json.gz` from the UCSD Goodreads dataset into a `data/` folder, without unzipping
2. **Nuse v2:** run `python train_nuse.py`. It prints per-genre results and creates `model/nuse_model.joblib` and the fixed test set
3. **Nuse v3:**
   - Run `python export_for_colab.py`. It rebuilds the same sample, checks that the test reviews match the saved ones, and creates `data/nuse_colab_data.json.gz`
   - Open `notebooks/nuse_transformer_colab.ipynb` in Google Colab with a GPU runtime, upload that file, and run the cells. The notebook starts in a quick smoke-test mode, so set `SMOKE_TEST = False` for the real training
   - Download the resulting zip and extract it into `model/nuse_transformer`
4. In the app, use "Re-rate all with Nuse" to rate earlier reviews with the new model

## Privacy

My reviews are stored in a local SQLite database inside `instance/`, which is excluded from Git. Only the code is published.

## Data and credits

Training data comes from the UCSD Book Graph (Goodreads reviews). The authors released it for academic use only and ask that it not be redistributed, so the data files are not included in this repository. If you use the dataset, please cite:

- Mengting Wan and Julian McAuley. "Item Recommendation on Monotonic Behavior Chains." RecSys 2018.
- Mengting Wan, Rishabh Misra, Ndapa Nakashole, and Julian McAuley. "Fine-Grained Spoiler Detection from Large-Scale Review Corpora." ACL 2019.

Nuse v3 builds on DistilBERT: Victor Sanh, Lysandre Debut, Julien Chaumond, and Thomas Wolf. "DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter." 2019.