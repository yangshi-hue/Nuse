The process of training  Nuse:
1. Downloaded the small datasets of comic book reviews to work with .https://mcauleylab.ucsd.edu/public_datasets/pml_data/
2. Moved the dataset into Data folder and unzipped by this command python -c "import gzip; print(next(iter(gzip.open('data/goodreads_reviews_comics_graphic.json.gz','rt',encoding='utf-8'))))"
3. Then i put that in the gitignore  file again 
4. and created the Train_Nuse.py file to train the Nuse and then run the Nuse
Here's how the nuse works and i read the data
upon training, Nuse error rating was 36% lower than the average guesser  because 
A. nuse is a  word scoring based system, it turns review into word clues. it counts the words and two word phrases in the review like "loved","boring","waste of tune". which gives nore wieght to distictive words .thats the TF-IDF parts of the code.
#**TF-IDF** (Term Frequency–Inverse Document Frequency) is ==a scoring method in text analysis and search that measures how important a specific word is to a single document within a larger collection of documents==,
B. it learns how much the clue is worth.
- "loved" pushes the rating up
- "amazing" pushes it up a lot
- "boring" pushes it down
- "waste of time" pushes it down a lot
- "the" does almost nothing
**How did it get those scores?** It was shown about 35,500 reviews with the real star ratings and adjusted the scores again and again until its guesses matched the real ratings as closely as possible. The other 8,900 reviews were hidden during training, and those are the ones used for the test.
**What Nuse can't do:**

- It doesn't understand the story. It only counts clues, so a review full of dark words ("shocking, disturbing, haunting") that you loved can score lower than it deserves
- Sarcasm fools it
- It only knows the words from comics reviews so far, so unfamiliar vocabulary gives it nothing to work with
: The methods and techniques working inside the Nuse are 
|Step|Technique|What it does|
|---|---|---|
|Cleaning|**Regular expressions** (text preprocessing)|Strips phrases like "2.5 out of 5" so the model can't read the answer straight from the text. Also removes line breaks and extra spaces|
|Filtering|Simple rules|Drops very short reviews and mostly non-English ones|
|Sampling|**Reservoir sampling**|Reads the huge file once while keeping a fair random sample, without loading everything into memory|
|Balancing|**Undersampling**|Keeps equal numbers of 1-, 2-, 3-, 4-, and 5-star reviews, so Nuse isn't tempted to always guess "4"|
|Splitting|**Stratified train/test split** (80/20)|Trains on 80% and tests on 20% it has never seen, with the same star mix in both|
|Finding the clues|**TF-IDF** with **unigrams and bigrams**|Turns each review into numbers: one for every word and two-word phrase. Words that appear in nearly every review count for less, and rare, distinctive ones count for more|
|Learning the scores|**Ridge regression** (linear regression with L2 regularization)|Learns one weight for each word and phrase. Regularization keeps the weights modest, so it doesn't memorize odd reviews|
|Output|**Clipping**|Keeps predictions between 1 and 5 stars|
|Judging|**MAE, within-1-star accuracy, correlation**|Compared against a **baseline** that always guesses the average|
5. then i created inspect_nuse.py folder
#A leak was fixed 
Some reviewers write their own rating inside the review. In the very first record you printed, the reviewer ended with "I am giving it 2.5 out of 5 stars". That sentence is the answer to the exact question Nuse is being tested on.

**Why that's a problem:** imagine a school test where some of the questions have the answers written in them. A student could score well by finding those answers without understanding anything. If the review says "five stars" and the real rating is 5, Nuse could learn "the words _five stars_ mean a high rating". That's reading the answer, not judging how good the writing sounds. Your first word list showed it happening: "five stars" was one of the top pushes-up phrases (+2.40).

**What was fixed:** the cleaning step now deletes those rating phrases before Nuse sees the text. That covers digit forms like "4 stars" and "3.5/5", spelled-out ones like "five stars" and "two out of five", and out-of-ten ones like "8/10". The first version of the cleaning missed the spelled-out words.

**Why it matters for the app:** the app uses the same cleaning when you save a review. If you write "I'd give it 8/10" at the end of one, Nuse ignores that sentence and judges your other words. Otherwise it would copy your number and the closeness line would be meaningless.

**How big was it?** Small. After the fix the error barely changed (0.768 to 0.766), because few reviewers write their rating out in words. The fix was a precaution, and the numbers on your resume are now ones you can defend if someone asks whether anything leaked.
Make a note of something
i retrieved the larger dataset to train nuse more accurately..

, [[create a link]], or try [the Importer](obsidian://show-plugin?id=obsidian-importer)!

When you're ready, delete this note and make the vault your own.