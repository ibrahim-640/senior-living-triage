# Senior Living Email Triage

A staged machine learning project that reads sales and marketing emails from senior living communities and classifies them by community type, with the longer-term goal of extracting key details, routing the emails, and answering questions about them.

## The problem

Senior living professionals receive a high volume of promotional emails from communities across the US and Canada. Sorting them by hand is slow and inconsistent. This project builds a system that:

1. **Classifies** each email as Independent Living, Assisted Living, Memory Care, or Other/Mixed
2. **Extracts** details such as location, pricing, and offers
3. **Routes** emails to the right folder or person
4. **Answers questions** about the collection using retrieval-augmented generation (RAG)

## Data

All data is **synthetic**. No real emails or personal information are used. Both versions are deliberately messy: inconsistent label spellings, placeholder values, missing fields, duplicates, US and Canadian formats, and uneven class sizes.

| Version | Emails | Description |
|---------|-------:|-------------|
| v1 | 825 | Generated from a small set of templates. Too easy: models score 100% |
| v2 | 1,230 | More varied wording, generic subjects, passing mentions of other community types, typos, very short emails, new messy label variants, a few wrong labels, and some emails with too little information to classify |

## Progress

| Stage | Focus | Status |
|-------|-------|--------|
| 1 | Data loading and cleaning | Done |
| 2 | Baseline models and evaluation | Done |
| 3 | Neural network (PyTorch) | Done |
| 4 | Embeddings and transformers | Done |
| 5 | LLM comparison | Planned |
| 6 | RAG layer | Planned |
| 7 | API and deployment | Planned |

## Project structure

```
data/raw/         original CSVs (never edited)
data/processed/   cleaned data (emails_clean.csv, emails_v2_clean.csv)
notebooks/        one notebook per stage
src/data.py       reusable cleaning function: clean_emails(path)
```

Notebooks:

- `01_explore_and_clean.ipynb`: load, inspect and clean the v1 data
- `02_baseline_models.ipynb`: split, dummy baseline, TF-IDF + logistic regression on v1
- `03_v2_clean.ipynb`: clean the v2 data with `src/data.py`
- `04_v2_models.ipynb`: the same model on v2, with error analysis
- `05_from_scratch.ipynb`: logistic regression written from scratch in NumPy and compared with scikit-learn

---

## Stage 1: Data cleaning and exploration (v1)

**Notebook:** `notebooks/01_explore_and_clean.ipynb`

### Findings

| Item | Result |
|------|--------|
| Raw dataset | 825 emails, 6 columns |
| Missing values | `subject` 43, `body` 11, `community_type` 47 |
| Raw label variants | 20 distinct spellings for 4 true classes (case, separators, trailing spaces, abbreviations such as IL / AL / MC) |
| Missing labels | 47 = 31 truly empty + 16 `N/A` placeholders (Pandas hides `N/A` by default) |
| Duplicates removed | 24 |
| Final labeled dataset | 770 emails |
| Engineered features | `body_length` (mean 221 chars, max 302, 0 for empty bodies), `mentions_price` (614 of 770 emails, 79.7%), `month` (1 to 10) |
| Empty bodies | 11 emails (1.4%) have a body length of 0, so the model must rely on the subject line alone for those rows. No email has both an empty subject and an empty body |

### Decisions

- **`N/A` mapped to Other/Mixed.** Of the 16 `N/A` emails, only 1 mentioned each community type, and the ones I read were newsletters or placement-advisor messages, so none promoted a single community type.
- **31 unlabeled rows set aside.** A supervised model can't learn from rows without labels. The missing labels looked random, so dropping them shouldn't bias the model.
- **Duplicates removed before any train/test split**, so copies of the same email can't appear in both sets and inflate the score (data leakage).
- **Engineered three features:** `body_length`, `mentions_price` (body contains $, USD or CAD), and `month` (from the email date).

### Class balance after cleaning

| Class | Emails | Share |
|-------|-------:|------:|
| Independent Living | 293 | 38.1% |
| Assisted Living | 223 | 29.0% |
| Other/Mixed | 151 | 19.6% |
| Memory Care | 103 | 13.4% |

**Majority-class baseline accuracy: 0.381.** Any real model has to beat this.

### Observations that affect modeling

- Memory Care is only 13% of the data, so accuracy alone can hide poor performance on it. I track per-class recall and use stratified splits.
- Other/Mixed is a catch-all containing newsletters, placement advisors, multi-service campuses and `N/A` rows, so it is likely the hardest class to learn.
- Some emails have no subject or an empty body, so the model has to handle missing text.
- `mentions_price` separates Other/Mixed (29% mention a price) from the three specific community types (91-93%), but it doesn't distinguish those three from each other, so the text itself has to carry that signal.
- The emails come from a small set of templates, so scores on this data will be higher than on real inbox mail.

---

## Stage 2a: Baseline models on v1

**Notebook:** `notebooks/02_baseline_models.ipynb`

Stratified split (70% train / 15% validation / 15% test: 539 / 115 / 116 emails). The vectorizer is fit on the training set only. The test set was not used.

| Model | Validation accuracy |
|-------|--------------------:|
| Majority-class dummy | 0.383 |
| TF-IDF + logistic regression | 1.000 |

Train accuracy was also 1.000, with a perfect confusion matrix.

### What the perfect score means

A score of 1.00 is a warning, not a success. Further experiments showed that the signal is redundant:

| Input | Validation accuracy |
|-------|--------------------:|
| Subject only | 0.983 |
| Body only | 0.991 |
| Label keywords masked out | 1.000 |

- The top-weighted words were mostly sensible (`memory care`, `dementia`, `medication`, `maintenance free`), but some came from template artifacts (`tour`, `lunch`, `place contact`).
- This is not data leakage (no duplicates across sets, vectorizer fit on train only). It is **template repetition**: every validation email has near-copies in the training set.
- Conclusion: v1 cannot distinguish a good model from a lucky one, so I built a harder v2 dataset.

---

## Stage 2b: Baseline model on v2

**Notebooks:** `notebooks/03_v2_clean.ipynb`, `notebooks/04_v2_models.ipynb`

### Cleaning v2 with a reusable function

The Stage 1 logic now lives in `src/data.py` as `clean_emails(path)`. It prints the raw row count, any label values it could not map, and the row counts after dropping unlabeled rows and duplicates. Running it on v2 revealed two label problems the v1 mapping did not cover:

| Unmapped value | Rows | Kind | Fix |
|----------------|-----:|------|-----|
| `Memory  Care` (two spaces) | 11 | Formatting | Collapse repeated whitespace |
| `Indep. Living` | 33 | Vocabulary | Add an explicit mapping entry |

Without the printout of unmapped values, 44 correctly labeled rows would have been silently dropped.

| Step | Rows |
|------|-----:|
| Raw v2 | 1,230 |
| After dropping unlabeled (38) | 1,192 |
| After removing duplicates (30) | 1,162 |

| Class | Emails | Share |
|-------|-------:|------:|
| Independent Living | 418 | 36.0% |
| Assisted Living | 340 | 29.3% |
| Other/Mixed | 278 | 23.9% |
| Memory Care | 126 | 10.8% |

**Majority-class baseline accuracy: 0.36.**

### Results

Stratified split: 813 train / 174 validation / 175 test. Test set untouched.

| Input | Validation accuracy |
|-------|--------------------:|
| Subject only | 0.724 |
| Body only | 0.908 |
| Subject + body | 0.960 |

Train accuracy for subject + body is 0.973, so the train/validation gap is only 1.3 points: the model generalizes. Training accuracy below 1.0 shows that some rows cannot be learned.

| Class | Precision | Recall | F1 | Support |
|-------|----------:|-------:|---:|--------:|
| Assisted Living | 0.94 | 0.98 | 0.96 | 51 |
| Independent Living | 0.94 | 0.97 | 0.95 | 63 |
| Memory Care | 1.00 | 0.84 | 0.91 | 19 |
| Other/Mixed | 1.00 | 0.98 | 0.99 | 41 |

Macro F1: 0.95.

### Manual review of the data

In a review of 8 random v2 emails, the body alone identified the class in 7, and the subject was generic in 3 of them. Class cues are mostly paraphrased ("no yard work", "55+ community", "medication management") rather than the literal label name. No label errors showed up in that sample.

### Error analysis (7 validation errors)

| Cause | Errors |
|-------|-------:|
| Too little information in the email (for example "Tours are available Monday to Saturday.") | 4 |
| Label looks wrong, model was right | 2 |
| Genuine model error | 1 |

- All 3 Memory Care misses are data problems (two wrong labels and one email with no information), so the lowest-recall class is not a model weakness.
- With 4 unclassifiable emails out of 174, the realistic ceiling is about 0.977, so 0.96 is close to it. Better labels would help more than further model tuning.
- Memory Care has only 19 validation emails, so each email is worth about 5 points of recall.

---

## Stage 2c: Logistic regression from scratch

**Notebook:** `notebooks/05_from_scratch.ipynb`

Softmax regression written in NumPy: softmax, cross-entropy loss, a hand-derived gradient, and a gradient descent loop, trained on the same TF-IDF features and split as Stage 2b. Two checks confirmed the implementation:

- The initial loss with all weights at zero equals ln 4 = 1.3863, as expected for uniform probabilities over 4 classes.
- The analytic gradient matched a numerical (finite-difference) estimate to 8 decimal places.

### Learning rate

Gradient descent for 300 steps, no regularization:

| Learning rate | Final training loss | Validation accuracy |
|--------------:|--------------------:|--------------------:|
| 0.1 | 0.9493 | 0.845 |
| 1 | 0.2964 | 0.954 |
| 10 | 0.0903 | 0.960 |
| 50 | 0.0221 | 0.966 |
| 200 | 0.0026 | 0.948 |

- lr=0.1 is too small: after 300 steps the loss is still high (underfitting).
- No learning rate diverged, because TF-IDF values are small, so the gradients are small and large step sizes are needed. Learning rates cannot be compared across problems.
- The lowest training loss (lr=200) did not give the best validation accuracy: the model memorizes the training emails.

### L2 regularization

Learning rate 10, 500 steps:

| L2 strength | Train accuracy | Validation accuracy | Mean absolute weight |
|------------:|---------------:|--------------------:|---------------------:|
| 0 | 0.986 | 0.966 | 0.288 |
| 1e-5 | 0.986 | 0.966 | 0.282 |
| 1e-4 | 0.985 | 0.966 | 0.240 |
| 1e-3 | 0.973 | 0.960 | 0.126 |
| 1e-2 | 0.531 | 0.517 | 0.051 |

Regularization shrinks the weights. Too much of it underfits: at 1e-2 both accuracies collapse. Differences of one email (0.6 points on 174 validation emails) are not treated as meaningful.

### Comparison with scikit-learn

| My model | Agreement with `LogisticRegression()` on validation |
|----------|----------------------------------------------------:|
| No regularization (λ = 0) | 98.3% (3 of 174 emails differ) |
| L2 matched to scikit-learn (λ = 1/813) | 100% |

- scikit-learn applies L2 regularization by default (`C=1.0`), which corresponds to λ = 1/(C·n) = 1/813 with n = 813 training emails. Once the objectives match, the two models make identical predictions.
- Plain gradient descent and scikit-learn's L-BFGS optimizer reach the same answer because the loss is convex.
- The 3 emails where the unregularized model and scikit-learn disagreed were all emails with too little information to classify (for example "Pricing starts at USD $5,950."). Disagreement between reasonable models is a cheap way to find uninformative or mislabeled emails.

---



- Neural network in PyTorch (Stage 3), reusing the same split and features
## Stage 3: Neural network (PyTorch)

**Notebook:** `notebooks/06_neural_net.ipynb`

One hidden layer (ReLU), trained with Adam and mini-batches of 32 on the same TF-IDF features and split as before. The 64-unit network has 124,804 parameters (logistic regression has 7,784). Autograd's gradient for a model with no hidden layer matched my hand-written logistic regression gradient (max difference 1.7e-9 for weights, 2.0e-8 for biases).

| Setting (30 epochs) | Train loss | Validation loss | Validation accuracy |
|---------------------|-----------:|----------------:|--------------------:|
| hidden = 4 | 0.298 | 0.390 | 0.943 |
| hidden = 16 | 0.086 | 0.187 | 0.948 |
| hidden = 64 | 0.030 | 0.187 | 0.960 |
| hidden = 256 | 0.007 | 0.223 | 0.960 |
| dropout 0.3 | 0.041 | 0.186 | 0.954 |
| dropout 0.6 | 0.060 | 0.180 | 0.954 |

- hidden = 4 underfits (high training loss). hidden = 256 overfits in loss terms (tiny training loss, worse validation loss) while accuracy is unchanged, so loss revealed overfitting that accuracy hid.
- **Seed variation:** five seeds gave 0.954 to 0.966 (mean 0.959, std 0.004), about ±1 email on 174. Differences of one or two emails between settings are noise.
- **Early stopping:** the lowest validation loss came at epoch 18, with validation accuracy 0.960.

### Neural network vs logistic regression

Both reach 0.96 validation accuracy and make 7 errors each, 6 of them shared. The 4 emails where they differ are almost all emails with too little information, so the remaining errors come from the data, not from model capacity. The extra capacity of the network does not help on this dataset.

## Stage 4: Embeddings and a hybrid model

**Notebook:** `notebooks/07_embeddings.ipynb`

Each email is embedded with the pretrained `all-MiniLM-L6-v2` sentence transformer (384 dimensions, kept frozen), then classified with logistic regression. The `C` parameter was chosen on the validation set.

| C | Train | Validation |
|--:|------:|-----------:|
| 0.1 | 0.852 | 0.851 |
| 1 | 0.943 | 0.943 |
| 10 | 0.974 | 0.954 |
| 100 | 0.996 | 0.948 |

### TF-IDF vs embeddings vs hybrid

| Model | Validation accuracy | Probe set (12 hand-written emails) |
|-------|--------------------:|-----------------------------------:|
| TF-IDF + logistic regression | 0.960 | 10 / 12 |
| Embeddings + logistic regression | 0.954 | 11 / 12 |
| Hybrid (TF-IDF + embeddings) | 0.971 | 12 / 12 |

- On the validation set the two single models are tied (167 vs 166 of 174), and only 4 of their 7 to 8 errors are shared.
- All 4 genuine embedding errors were Other/Mixed emails (hiring notices, newsletters, holiday greetings) that TF-IDF classified correctly. Other/Mixed is defined by the kind of email rather than its topic, and embeddings encode topic.
- The probe set (`data/probe_emails.csv`) holds 12 emails I wrote in my own words, avoiding the label vocabulary. TF-IDF missed two Memory Care emails that described memory loss without the training words, and embeddings recognised them. Embeddings missed one Assisted Living email that TF-IDF got right.
- The hybrid combines both feature sets in one logistic regression and got all 12 probe emails right, with the best validation score. The gains on validation are small (2 to 3 emails) and within seed noise, and the probe is too small to prove anything, so the evidence supports the hybrid but doesn't settle it.
### Final model and test result

Final model: hybrid TF-IDF + embeddings logistic regression with C =1, chosen on the validation set. The test set was used exactly once.

| Set | Accuracy |
|-----|---------:|
| Validation | 0.971 |
| Test (175 emails) | 0.949 |

95% bootstrap interval for the test accuracy: [fill in from Step 1].

| Class | Precision | Recall | F1 | Support |
|-------|----------:|-------:|---:|--------:|
| Assisted Living | 0.96 | 0.90 | 0.93 | 51 |
| Independent Living | 0.95 | 0.98 | 0.97 | 63 |
| Memory Care | 1.00 | 1.00 | 1.00 | 19 |
| Other/Mixed | 0.91 | 0.93 | 0.92 | 42 |

The 2-point drop from validation is expected: `C` was tuned on validation, and the test set has its own mix of ambiguous emails. Memory Care, the lowest-recall class on validation, is perfect on test, which confirms its earlier misses were label and data problems.
# manual review
In a manual review of the 9 test errors, 4 had too little information to classify, 4 had labels that appeared to be wrong (2 of those the model had right), and 1 was a clear model error. About 8 in 9 errors were data problems, consistent with the validation analysis.
## Next steps
- LLM comparison (Stage 5)
## How to run

```bash
git clone https://github.com/ibrahim-640/senior-living-triage.git
cd senior-living-triage
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Open the notebooks in `notebooks/` in order. To clean a dataset from code:

```python
from src.data import clean_emails
df = clean_emails("data/raw/senior_living_emails_v2.csv")