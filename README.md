# Lithuanian Product Review Sentiment Analysis

## Project Overview

This project builds a sentiment classifier for Lithuanian-language product reviews. Reviews are scraped from [Pigu.lt](https://pigu.lt), one of the largest e-commerce platforms in Lithuania, then cleaned, manually annotated, and used to fine-tune a multilingual transformer model using parameter-efficient LoRA adapters.

Lithuanian is a morphologically complex, low-resource language with limited publicly available labeled NLP datasets. This project addresses that gap by creating an original annotated sentiment dataset and demonstrating that efficient fine-tuning of a multilingual model can yield strong results even with a modest amount of labeled data.

The main implemented tasks are:

- scrape raw customer reviews from Pigu.lt product pages,
- clean and normalize the text data,
- manually label sentiment classes,
- augment and balance the dataset with synthetic neutral samples,
- train a transformer-based classifier with LoRA parameter-efficient fine-tuning,
- evaluate model performance and analyze results.

---

## Repository Structure
- `dataset.py` - scraper script for collecting reviews from Pigu.lt.
- `clean.ipynb` - notebook for preprocessing raw review data, cleaning text, deduplicating, and preparing training/test splits.
- `model.ipynb` - notebook for loading the cleaned dataset, tokenizing text, configuring the model, training with LoRA, and evaluating results.
- `predict.py` - script to predict sentiment for one or more Lithuanian texts provided by user.
- `pigu_reviews_raw.jsonl` - raw scraped review data before cleaning.
- `neutral_synthetic.jsonl` - synthetic neutral samples added to improve class balance.
- `train.jsonl` / `test.jsonl` - final train and test splits used by the model.


## Dataset

### Why Pigu.lt Reviews?

Pigu.lt is one of the most visited e-commerce sites in Lithuania, making its user reviews a natural source of authentic Lithuanian text. Customer reviews are particularly well suited for sentiment analysis because they express clear opinions across a range of products and writing styles, and they reflect real-world language use rather than formal text. Because very few labeled Lithuanian sentiment datasets exist publicly, building from this source fills a meaningful gap for the Lithuanian NLP language tasks.

### Data Collection

Reviews are collected using `dataset.py`, which scrapes review text from a configured list of Pigu.lt product review pages using `cloudscraper` and `BeautifulSoup`. The scraper extracts review body text and saves records to `pigu_reviews_raw.jsonl`.

### Cleaning and Preprocessing

`clean.ipynb` applies the following steps to the raw data:

- HTML tag and URL removal,
- punctuation normalization,
- lowercasing,
- spam review detection and removal,
- Lithuanian language filtering using `langdetect` (non-Lithuanian reviews are dropped),
- exact and near-duplicate removal,
- tokenization length filtering (very short or very long reviews are excluded).

The cleaned data is exported to both JSONL and CSV formats.

### Annotation

Sentiment labels were assigned manually using the exported CSV files outside the notebook. Each review was labeled as one of three classes:

| Label | Meaning |
|---|---|
| `positive` | The reviewer expresses satisfaction or recommends the product |
| `negative` | The reviewer expresses dissatisfaction or warns against the product |
| `neutral` | The review is factual, ambiguous, or mixed without a clear sentiment |

Edge cases (e.g., mixed-sentiment reviews, very short reviews) were labeled as `neutral`.

### Synthetic Data

Because neutral-sentiment reviews are underrepresented in e-commerce data (customers tend to write when they have a strong opinion), the neutral class was augmented with synthetic samples stored in `neutral_synthetic.jsonl`. These samples were generated with Claude AI to reflect factual or descriptive product descriptions without positive or negative sentiment, and were added to the dataset.

### Dataset Size and Structure

| Split | File | Samples |
|---|---|---|
| Train | `train.jsonl` | 261 |
| Test | `test.jsonl` | 66 |

> **Note:** Each JSONL record contains a `text` field (cleaned Lithuanian review) and a `label` field (`positive`, `negative`, or `neutral`).

---

## Why This Dataset is Useful

- **Low-resource language coverage.** Lithuanian has very few publicly available labeled NLP datasets. This corpus provides a reusable resource for future sentiment analysis or text classification work in Lithuanian.
- **Domain relevance.** E-commerce reviews are a high-value domain for sentiment analysis in industry applications (customer feedback, product monitoring, recommendation systems).
- **Realistic language.** The reviews reflect natural, informal Lithuanian as written by real users, including spelling variation, making models trained on this data more robust to real-world input.
- **Reproducibility.** The full pipeline from scraping to trained model is documented and scriptable, making it straightforward to extend with additional review sources or re-label for different tasks.

---

## Why XLM-RoBERTa for Lithuanian?

`xlm-roberta-base` was selected because:

- it was pre-trained on 100 languages including Lithuanian using SentencePiece subword tokenization, which handles Lithuanian morphology well,
- it has demonstrated strong cross-lingual transfer and competitive performance on low-resource languages,
- fine-tuning it with LoRA allows high-quality adaptation with far fewer trainable parameters than full fine-tuning, which is practical given the modest dataset size.

---

## Model Training

The model notebook `model.ipynb` uses:

- `FacebookAI/xlm-roberta-base` as the base model and tokenizer,
- Hugging Face `Trainer` and `datasets` library,
- PEFT / LoRA for parameter-efficient fine-tuning,
- evaluation metrics: accuracy, macro F1, precision, recall, and confusion matrix.

### Why LoRA?

Full fine-tuning of a model like XLM-RoBERTa requires updating all ~278M parameters, which is computationally expensive and prone to overfitting on small datasets. LoRA (Low-Rank Adaptation) instead injects small trainable rank-decomposition matrices into the attention layers, leaving the original weights frozen. This drastically reduces the number of trainable parameters while achieving performance comparable to full fine-tuning — making it well suited for this project's dataset size and hardware constraints.

### LoRA Configuration

| Parameter | Value |
|---|---|
| Rank (`r`) | 8 |
| Alpha (`lora_alpha`) | 16 |
| Dropout | 0.1 |
| Target modules | `query`, `value` (attention projection layers) |

### Training Parameters

| Parameter | Value |
|---|---|
| Epochs | 10 |
| Batch size | 16 |
| Learning rate | 2e-4 |
| Warmup ratio | 0.1 |
| Weight decay | 0.01 |
| Optimization metric | Macro F1-score |

Key training steps:
- load `train.jsonl` and `test.jsonl`,
- tokenize with a maximum length of 128 tokens,
- configure LoRA adapters targeting attention projection layers,
- train for multiple epochs with early stopping based on F1-macro,
- compare before/after training performance,
- save the fine-tuned model and tokenizer to `xlmr_lora_lithuanian_final/`.

## How to Run

1. Install required Python libraries:
   ```bash
   pip install transformers datasets peft accelerate scikit-learn seaborn matplotlib langdetect tqdm beautifulsoup4 cloudscraper
   ```

2. Run the scraper to collect raw reviews:
   ```bash
   python dataset.py
   ```

3. Open and run `clean.ipynb` to clean the raw data and produce `train.jsonl` / `test.jsonl`.

4. Open and run `model.ipynb` to train the model and evaluate performance.

5. Run inference on custom Lithuanian text:
   ```bash
   python predict.py
   ```

---

## Notes
- The scraper is built to work with Pigu.lt review pages and may require updates if the website structure changes.
- Manual labeling of sentiment is performed outside the notebook using csv files.
- The notebooks include comments and helper cells for each stage of the pipeline.
- The trained model is saved as `xlmr_lora_lithuanian_final/` and can be deployed for inference without requiring training libraries (PEFT).
- Model evaluation includes before/after training comparison with confusion matrices and performance metrics.

## Model improvement
Model can be improved by:
- adding more review sources,
- using a larger Lithuanian dataset,
- experimenting with other transformer architectures or fine-tuning strategies.
