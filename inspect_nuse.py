import joblib
import numpy as np

model = joblib.load('model/nuse_model.joblib')
vectorizer = model.named_steps['tfidfvectorizer']
ridge = model.named_steps['ridge']

words = np.array(vectorizer.get_feature_names_out())
weights = ridge.coef_
order = np.argsort(weights)

print(f'Starting point before reading any words: {ridge.intercept_:.2f} stars')
print(f'Number of words and phrases Nuse knows: {len(words)}\n')

print('Words and phrases that push the rating DOWN the most:')
for i in order[:20]:
    print(f'  {weights[i]:+.2f}  {words[i]}')

print('\nWords and phrases that push the rating UP the most:')
for i in order[::-1][:20]:
    print(f'  {weights[i]:+.2f}  {words[i]}')