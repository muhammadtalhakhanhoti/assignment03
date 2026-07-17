"""
train_bert.py
-------------
Fine-tunes a bert-base-uncased model for 3-class Twitter sentiment
classification (positive / negative / neutral), evaluates it, and saves
the trained model + tokenizer + label map so app.py can load it.

Usage:
    python train_bert.py --data dataset/twitter_sentiment.csv --epochs 3

Outputs:
    saved_bert_model/            trained model, tokenizer, label_map.json
    graphs/loss_curve.png
    graphs/accuracy_curve.png
    graphs/confusion_matrix.png
    graphs/class_distribution.png
    graphs/confidence_histogram.png
    graphs/classification_report.txt
"""

import argparse
import json
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
from torch.utils.data import Dataset, DataLoader
from torch.optim import AdamW

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_recall_fscore_support,
    classification_report,
    confusion_matrix,
)

from transformers import BertTokenizerFast, BertForSequenceClassification, get_linear_schedule_with_warmup


TEXT_COL_CANDIDATES = ["text", "tweet", "Tweet", "TweetText", "content"]
LABEL_COL_CANDIDATES = ["sentiment", "label", "Sentiment", "Label", "class"]


def resolve_columns(df):
    text_col = next((c for c in TEXT_COL_CANDIDATES if c in df.columns), None)
    label_col = next((c for c in LABEL_COL_CANDIDATES if c in df.columns), None)
    if text_col is None or label_col is None:
        raise ValueError(
            f"Could not find text/label columns in dataset. "
            f"Columns present: {list(df.columns)}. "
            f"Expected one of {TEXT_COL_CANDIDATES} for text and "
            f"one of {LABEL_COL_CANDIDATES} for label."
        )
    return text_col, label_col


class TweetDataset(Dataset):
    def __init__(self, texts, labels, tokenizer, max_len=64):
        self.texts = texts
        self.labels = labels
        self.tokenizer = tokenizer
        self.max_len = max_len

    def __len__(self):
        return len(self.texts)

    def __getitem__(self, idx):
        enc = self.tokenizer(
            str(self.texts[idx]),
            truncation=True,
            padding="max_length",
            max_length=self.max_len,
            return_tensors="pt",
        )
        item = {k: v.squeeze(0) for k, v in enc.items()}
        item["labels"] = torch.tensor(self.labels[idx], dtype=torch.long)
        return item


def plot_and_save(fig_path, plot_fn):
    plt.figure(figsize=(7, 5))
    plot_fn()
    plt.tight_layout()
    plt.savefig(fig_path, dpi=150)
    plt.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default="dataset/twitter_sentiment.csv")
    parser.add_argument("--model_name", default="bert-base-uncased")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--max_len", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--output_dir", default="saved_bert_model")
    parser.add_argument("--graphs_dir", default="graphs")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.graphs_dir, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # ---------- Load data ----------
    df = pd.read_csv(args.data)
    text_col, label_col = resolve_columns(df)
    df = df[[text_col, label_col]].dropna()
    df[label_col] = df[label_col].astype(str).str.strip().str.lower()

    classes = sorted(df[label_col].unique())
    label2id = {label: i for i, label in enumerate(classes)}
    id2label = {i: label for label, i in label2id.items()}
    df["label_id"] = df[label_col].map(label2id)

    print("Classes found:", classes)

    # class distribution graph
    plot_and_save(
        os.path.join(args.graphs_dir, "class_distribution.png"),
        lambda: (
            df[label_col].value_counts().plot(kind="bar", color=["#4C72B0", "#DD8452", "#55A868"]),
            plt.title("Dataset Class Distribution"),
            plt.xlabel("Sentiment"),
            plt.ylabel("Count"),
        ),
    )

    # ---------- Split ----------
    train_df, temp_df = train_test_split(
        df, test_size=0.3, stratify=df["label_id"], random_state=42
    )
    val_df, test_df = train_test_split(
        temp_df, test_size=0.5, stratify=temp_df["label_id"], random_state=42
    )
    print(f"Train: {len(train_df)}  Val: {len(val_df)}  Test: {len(test_df)}")

    # ---------- Tokenizer / Model ----------
    tokenizer = BertTokenizerFast.from_pretrained(args.model_name)
    model = BertForSequenceClassification.from_pretrained(
        args.model_name, num_labels=len(classes)
    ).to(device)

    train_ds = TweetDataset(train_df[text_col].tolist(), train_df["label_id"].tolist(), tokenizer, args.max_len)
    val_ds = TweetDataset(val_df[text_col].tolist(), val_df["label_id"].tolist(), tokenizer, args.max_len)
    test_ds = TweetDataset(test_df[text_col].tolist(), test_df["label_id"].tolist(), tokenizer, args.max_len)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size)

    optimizer = AdamW(model.parameters(), lr=args.lr)
    total_steps = len(train_loader) * args.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=0, num_training_steps=total_steps)

    train_losses, val_losses = [], []
    train_accs, val_accs = [], []

    def run_epoch(loader, training):
        model.train() if training else model.eval()
        total_loss, all_preds, all_labels = 0.0, [], []
        for batch in loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            if training:
                optimizer.zero_grad()
                outputs = model(**batch)
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()
            else:
                with torch.no_grad():
                    outputs = model(**batch)
                    loss = outputs.loss
            total_loss += loss.item()
            preds = torch.argmax(outputs.logits, dim=1).detach().cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(batch["labels"].detach().cpu().numpy())
        avg_loss = total_loss / len(loader)
        acc = accuracy_score(all_labels, all_preds)
        return avg_loss, acc

    # ---------- Training loop ----------
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(train_loader, training=True)
        va_loss, va_acc = run_epoch(val_loader, training=False)
        train_losses.append(tr_loss)
        val_losses.append(va_loss)
        train_accs.append(tr_acc)
        val_accs.append(va_acc)
        print(
            f"Epoch {epoch}/{args.epochs} "
            f"train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}"
        )

    # ---------- Loss / Accuracy curves ----------
    epochs_range = list(range(1, args.epochs + 1))
    plot_and_save(
        os.path.join(args.graphs_dir, "loss_curve.png"),
        lambda: (
            plt.plot(epochs_range, train_losses, marker="o", label="Train Loss"),
            plt.plot(epochs_range, val_losses, marker="o", label="Validation Loss"),
            plt.title("Training vs Validation Loss"),
            plt.xlabel("Epoch"), plt.ylabel("Loss"), plt.legend(),
        ),
    )
    plot_and_save(
        os.path.join(args.graphs_dir, "accuracy_curve.png"),
        lambda: (
            plt.plot(epochs_range, train_accs, marker="o", label="Train Accuracy"),
            plt.plot(epochs_range, val_accs, marker="o", label="Validation Accuracy"),
            plt.title("Training vs Validation Accuracy"),
            plt.xlabel("Epoch"), plt.ylabel("Accuracy"), plt.legend(),
        ),
    )

    # ---------- Test evaluation ----------
    model.eval()
    all_preds, all_labels, all_confidences = [], [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = {k: v.to(device) for k, v in batch.items()}
            outputs = model(**batch)
            probs = torch.softmax(outputs.logits, dim=1)
            confs, preds = torch.max(probs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(batch["labels"].cpu().numpy())
            all_confidences.extend(confs.cpu().numpy())

    acc = accuracy_score(all_labels, all_preds)
    precision, recall, f1, _ = precision_recall_fscore_support(all_labels, all_preds, average="weighted")
    report = classification_report(all_labels, all_preds, target_names=[id2label[i] for i in range(len(classes))])

    print("\n===== TEST SET RESULTS =====")
    print(f"Accuracy:  {acc:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")
    print(report)

    with open(os.path.join(args.graphs_dir, "classification_report.txt"), "w") as f:
        f.write(f"Accuracy:  {acc:.4f}\n")
        f.write(f"Precision: {precision:.4f}\n")
        f.write(f"Recall:    {recall:.4f}\n")
        f.write(f"F1 Score:  {f1:.4f}\n\n")
        f.write(report)

    # Confusion matrix
    cm = confusion_matrix(all_labels, all_preds)
    plot_and_save(
        os.path.join(args.graphs_dir, "confusion_matrix.png"),
        lambda: (
            plt.imshow(cm, cmap="Blues"),
            plt.title("Confusion Matrix"),
            plt.colorbar(),
            plt.xticks(range(len(classes)), classes, rotation=45),
            plt.yticks(range(len(classes)), classes),
            plt.xlabel("Predicted"), plt.ylabel("Actual"),
            [plt.text(j, i, cm[i, j], ha="center", va="center",
                       color="white" if cm[i, j] > cm.max() / 2 else "black")
             for i in range(cm.shape[0]) for j in range(cm.shape[1])],
        ),
    )

    # Confidence histogram
    plot_and_save(
        os.path.join(args.graphs_dir, "confidence_histogram.png"),
        lambda: (
            plt.hist(all_confidences, bins=20, color="#4C72B0"),
            plt.title("Prediction Confidence Distribution (Test Set)"),
            plt.xlabel("Confidence"), plt.ylabel("Number of Predictions"),
        ),
    )

    # ---------- Save model ----------
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)
    with open(os.path.join(args.output_dir, "label_map.json"), "w") as f:
        json.dump(id2label, f)

    print(f"\nModel, tokenizer, and label map saved to '{args.output_dir}/'")
    print(f"Graphs saved to '{args.graphs_dir}/'")


if __name__ == "__main__":
    main()
