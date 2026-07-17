# Twitter Sentiment Analysis — BERT + PyQt5 GUI

NLP Lab, Assignment 03: fine-tunes `bert-base-uncased` for 3-class sentiment
classification (positive / negative / neutral) on a Twitter dataset, and
connects the saved model to a PyQt5 desktop GUI.

## 1. Dataset Source

**No dataset was supplied for this assignment**, so `generate_dataset.py`
builds a synthetic CSV (`dataset/twitter_sentiment.csv`, ~3,000 tweets,
roughly balanced across positive/negative/neutral) from templated sentences
so the whole pipeline runs end-to-end out of the box.

> **Before final submission, replace it with a real dataset** if your
> instructor expects one scraped from actual tweets, e.g.:
> - Sentiment140 — https://www.kaggle.com/datasets/kazanova/sentiment140
> - Twitter US Airline Sentiment — https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
>
> Just save it as a CSV with a text column (`text`/`tweet`) and a label
> column (`sentiment`/`label`) — `train_bert.py` and `app.py` auto-detect
> either naming convention, no code changes needed.

## 2. Folder Structure

```
assignment_03_bert_twitter_sentiment/
├── train_bert.py          # trains BERT, evaluates, saves model + graphs
├── app.py                 # PyQt5 GUI application
├── generate_dataset.py    # builds the synthetic dataset (run once)
├── requirements.txt
├── README.md
├── dataset/
│   └── twitter_sentiment.csv
├── saved_bert_model/      # created by train_bert.py (model, tokenizer, label_map.json)
├── graphs/                # created by train_bert.py (all result graphs)
└── screenshots/           # add your own screenshots here before submitting
```

## 3. Installation

```bash
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

## 4. Training

```bash
python generate_dataset.py      # only needed if dataset/twitter_sentiment.csv is missing
python train_bert.py --epochs 3 --batch_size 16
```

This will:
1. Load `dataset/twitter_sentiment.csv`, split it 70/15/15 into train/val/test.
2. Fine-tune `bert-base-uncased` for the given number of epochs.
3. Print accuracy, precision, recall, F1, and a full classification report
   on the held-out test set.
4. Save to `graphs/`:
   - `class_distribution.png`
   - `loss_curve.png` (train vs validation)
   - `accuracy_curve.png` (train vs validation)
   - `confusion_matrix.png`
   - `confidence_histogram.png`
   - `classification_report.txt`
5. Save the trained model, tokenizer, and `label_map.json` to `saved_bert_model/`.

Training on CPU is slow (expect 5–15+ minutes per epoch depending on your
machine); a CUDA GPU speeds this up considerably. Reduce `--epochs` or use
a smaller `--max_len` if you need a quicker run for testing.

## 5. Running the GUI

```bash
python app.py
```

Then in the application:
1. **Load Model** → select the `saved_bert_model/` folder.
2. **Load Dataset CSV** → select `dataset/twitter_sentiment.csv` (or any CSV
   with a text column).
3. Click any tweet in the list to see its predicted sentiment, confidence,
   and emoji indicator.
4. Or type your own sentence in the **Manual Input** box and click **Predict**.
5. The status bar at the bottom reports load/prediction status at every step.

## 6. Evaluation Metrics (fill in after your own training run)

| Metric    | Value |
|-----------|-------|
| Accuracy  |       |
| Precision |       |
| Recall    |       |
| F1 Score  |       |

(See `graphs/classification_report.txt` after training for exact numbers.)

## 7. Paul's Critical Thinking Standards

- **Clarity** — the dataset has one text column and one sentiment label
  column (positive/negative/neutral); the GUI workflow is load model →
  load dataset → click a tweet or type text → view prediction.
- **Accuracy** — metrics are computed on a held-out test split the model
  never trained or tuned on, and reported as-is (see `graphs/classification_report.txt`).
- **Precision** — model: `bert-base-uncased`; split: 70/15/15
  train/val/test, stratified by label; default run: 3 epochs, batch size 16,
  max sequence length 64, learning rate 2e-5.
- **Relevance** — the loss/accuracy curves show over/underfitting across
  epochs, the confusion matrix shows which classes get confused, and the
  confidence histogram shows how sure the model tends to be.
- **Depth** — short, ambiguous, sarcastic, or slang-heavy tweets are the
  most likely source of misclassification, especially between neutral and
  the other two classes.
- **Logic** — training saves the model+tokenizer+label map together;
  the GUI loads all three together, so predictions always use consistent
  label indices.
- **Fairness** — because no external dataset was provided, the shipped
  dataset is templated/synthetic and does not reflect the vocabulary,
  slang, or class imbalance of real-world tweets; a real dataset should
  be substituted before drawing conclusions about real-world performance.

## 8. Submission Checklist

- [ ] Real dataset substituted (or synthetic one clearly disclosed, as above)
- [ ] `train_bert.py` run to completion, `saved_bert_model/` and `graphs/` populated
- [ ] Screenshots added to `screenshots/` (GUI home, model loading, dataset
      loading, prediction result)
- [ ] Short report written referencing the graphs and metrics above
- [ ] Code pushed to a GitHub repository
