# IMDB Movie Review Sentiment Analysis (NLP)

A text classification pipeline that predicts whether a movie review is **positive** or **negative**, built as Project 4 of the DecodeLabs Data Science Industrial Training (Batch 2026). This project focuses on turning raw, unstructured text into a mathematical representation a machine learning model can learn from — and comparing two classic classifiers on that representation.

## Dataset

- **Source:** IMDB Dataset of 50K Movie Reviews (Kaggle)
- **Size:** 50,000 reviews, perfectly balanced — 25,000 positive, 25,000 negative
- **Columns:** `review` (raw text), `sentiment` (positive/negative)

## Pipeline

The core idea: machine learning models don't operate on raw text, they operate on numbers. This pipeline is the bridge between the two.

**1. Text Cleaning**
Lowercasing, HTML tag removal (the raw reviews contain leftover `<br />` tags from web scraping), and punctuation/number stripping.

**2. Tokenization & Custom Stop-Word Removal**
Reviews are tokenized using NLTK's `word_tokenize`. Standard stop-word lists remove common filler words (*the*, *is*, *at*...) but also strip out negations like *not* and *no* by default — which silently flips sentiment (*"not happy"* becomes *"happy"*). This pipeline explicitly excludes negations from the stop-word list before filtering.

**3. POS-Guided Lemmatization**
Words are reduced to their dictionary base form using `WordNetLemmatizer`, guided by Part-of-Speech tags (via `pos_tag`). Without a POS tag, the lemmatizer defaults to treating every word as a noun, which means verbs like *"went"* fail to reduce to *"go"*. Mapping Treebank POS tags to WordNet's format ensures each word is lemmatized correctly based on its actual grammatical role in the sentence.

**4. TF-IDF Vectorization**
Cleaned, lemmatized text is converted into a numerical matrix using `TfidfVectorizer`:
- `max_features=10000` — caps vocabulary size to control dimensionality and memory usage
- `min_df=2` — excludes terms appearing in only one review (likely typos/noise)
- `ngram_range=(1,2)` — captures both single words and two-word phrases (e.g. *"not good"*), preserving some negation context that unigrams alone would lose

The resulting matrix is stored in SciPy's sparse CSR format by default, since the matrix is ~99% zeros (most words don't appear in most reviews) — storing it densely would be extremely memory-inefficient.

**5. Classification**
Two models were trained and compared on the same TF-IDF features.
Both models perform in a balanced way across the positive and negative classes, with no meaningful bias toward either. The Linear SVM outperforms Naive Bayes, consistent with SVM generally handling high-dimensional sparse text features more effectively than a probabilistic independence-assumption model like Naive Bayes.

## Key Findings

- Explicitly preserving negations in the stop-word list is essential — without this step, negated reviews get misclassified.
- Individual word-level analysis of the trained Naive Bayes model showed that strong sentiment words (*fantastic*, *waste time*) carry clear, correctly-signed signal, but some short or generic words (*absolutely*, *minute*) can carry unexpected bias from how they co-occurred in training data — a reminder that bag-of-words models learn from correlation, not true semantic meaning.
- Rare but meaningful bigrams (e.g. *"not bad"*) can end up under-represented once `max_features` caps the vocabulary, occasionally causing subtle misclassifications on short, nuanced inputs. Capturing this level of nuance more reliably would require contextual embeddings (Word2Vec/BERT), which is outside the scope of a TF-IDF + classical ML pipeline.

## Tech Stack

`Python` · `NLTK` · `scikit-learn` · `pandas` · `NumPy`
