"""
app.py
------
PyQt5 desktop GUI for the Twitter Sentiment Analysis assignment.

Features implemented (per assignment spec):
    - Load Model button      -> loads a saved BERT model + tokenizer folder
    - Load Dataset button    -> loads a CSV of tweets
    - Tweet list             -> shows loaded tweets, click one to predict it
    - Manual text input      -> type any sentence
    - Predict button         -> runs prediction on the manual input
    - Status bar             -> shows model/dataset load status
    - Prediction result area -> shows predicted class + confidence
"""

import sys
import os
import json

import pandas as pd
import torch
from torch.nn.functional import softmax

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout,
    QPushButton, QLabel, QListWidget, QTextEdit, QLineEdit, QFileDialog,
    QProgressBar, QGroupBox, QSplitter, QFrame, QMessageBox
)
from PyQt5.QtCore import Qt
from PyQt5.QtGui import QFont

from transformers import BertTokenizerFast, BertForSequenceClassification

TEXT_COL_CANDIDATES = ["text", "tweet", "Tweet", "TweetText", "content"]

SENTIMENT_COLORS = {
    "positive": "#22C55E",
    "negative": "#EF4444",
    "neutral": "#F59E0B",
}
SENTIMENT_EMOJI = {
    "positive": "\U0001F60A",  # 😊
    "negative": "\U0001F61E",  # 😞
    "neutral": "\U0001F610",   # 😐
}


class SentimentApp(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("Twitter Sentiment Analyzer — BERT + PyQt5")
        self.resize(1150, 700)

        self.model = None
        self.tokenizer = None
        self.id2label = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.df = None
        self.text_col = None

        self._build_ui()
        self._apply_styles()

    # ------------------------------------------------------------------
    # UI construction
    # ------------------------------------------------------------------
    def _build_ui(self):
        central = QWidget()
        self.setCentralWidget(central)
        outer = QVBoxLayout(central)
        outer.setContentsMargins(16, 16, 16, 16)
        outer.setSpacing(12)

        # ---- Top bar ----
        top_bar = QHBoxLayout()
        title = QLabel("\U0001F9E0  Twitter Sentiment Analyzer")
        title.setObjectName("titleLabel")
        top_bar.addWidget(title)
        top_bar.addStretch()

        self.model_status_label = QLabel("Model: not loaded")
        self.model_status_label.setObjectName("statusPill")
        self.dataset_status_label = QLabel("Dataset: not loaded")
        self.dataset_status_label.setObjectName("statusPill")
        top_bar.addWidget(self.model_status_label)
        top_bar.addWidget(self.dataset_status_label)
        outer.addLayout(top_bar)

        # ---- Main split: left panel | right panel ----
        splitter = QSplitter(Qt.Horizontal)
        outer.addWidget(splitter, stretch=1)

        # ===== LEFT PANEL =====
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        load_group = QGroupBox("Setup")
        load_layout = QVBoxLayout()
        self.load_model_btn = QPushButton("\U0001F4C2  Load Model")
        self.load_dataset_btn = QPushButton("\U0001F4C4  Load Dataset CSV")
        self.load_model_btn.clicked.connect(self.load_model)
        self.load_dataset_btn.clicked.connect(self.load_dataset)
        load_layout.addWidget(self.load_model_btn)
        load_layout.addWidget(self.load_dataset_btn)
        load_group.setLayout(load_layout)
        left_layout.addWidget(load_group)

        info_group = QGroupBox("Dataset Info")
        info_layout = QVBoxLayout()
        self.dataset_info_label = QLabel("No dataset loaded yet.")
        self.dataset_info_label.setWordWrap(True)
        info_layout.addWidget(self.dataset_info_label)
        info_group.setLayout(info_layout)
        left_layout.addWidget(info_group)

        list_group = QGroupBox("Loaded Tweets  (click one to predict)")
        list_layout = QVBoxLayout()
        self.search_box = QLineEdit()
        self.search_box.setPlaceholderText("Search tweets...")
        self.search_box.textChanged.connect(self.filter_tweets)
        self.tweet_list = QListWidget()
        self.tweet_list.itemClicked.connect(self.on_tweet_clicked)
        list_layout.addWidget(self.search_box)
        list_layout.addWidget(self.tweet_list)
        list_group.setLayout(list_layout)
        left_layout.addWidget(list_group, stretch=1)

        splitter.addWidget(left_panel)

        # ===== RIGHT PANEL =====
        right_panel = QWidget()
        right_layout = QVBoxLayout(right_panel)

        selected_group = QGroupBox("Selected Tweet")
        selected_layout = QVBoxLayout()
        self.selected_tweet_view = QTextEdit()
        self.selected_tweet_view.setReadOnly(True)
        self.selected_tweet_view.setFixedHeight(70)
        selected_layout.addWidget(self.selected_tweet_view)
        selected_group.setLayout(selected_layout)
        right_layout.addWidget(selected_group)

        # Prediction card
        pred_group = QGroupBox("Prediction Result")
        pred_layout = QVBoxLayout()
        self.pred_label = QLabel("—")
        self.pred_label.setObjectName("predictionLabel")
        self.pred_label.setAlignment(Qt.AlignCenter)
        self.confidence_label = QLabel("Confidence: —")
        self.confidence_label.setAlignment(Qt.AlignCenter)
        self.confidence_bar = QProgressBar()
        self.confidence_bar.setValue(0)
        pred_layout.addWidget(self.pred_label)
        pred_layout.addWidget(self.confidence_label)
        pred_layout.addWidget(self.confidence_bar)
        pred_group.setLayout(pred_layout)
        right_layout.addWidget(pred_group)

        # Manual input
        manual_group = QGroupBox("Manual Input")
        manual_layout = QVBoxLayout()
        self.manual_input = QTextEdit()
        self.manual_input.setPlaceholderText("Type a sentence to analyze...")
        self.manual_input.setFixedHeight(80)
        self.predict_btn = QPushButton("\u26A1  Predict")
        self.predict_btn.clicked.connect(self.predict_manual)
        manual_layout.addWidget(self.manual_input)
        manual_layout.addWidget(self.predict_btn)
        manual_group.setLayout(manual_layout)
        right_layout.addWidget(manual_group)

        right_layout.addStretch()
        splitter.addWidget(right_panel)
        splitter.setSizes([500, 550])

        # ---- Footer / status bar ----
        self.statusBar().showMessage("Ready. Load a model and a dataset to begin.")

    def _apply_styles(self):
        self.setStyleSheet("""
            QMainWindow { background-color: #0F172A; }
            QWidget { color: #E2E8F0; font-family: 'Segoe UI', Arial; font-size: 13px; }
            #titleLabel { font-size: 20px; font-weight: bold; color: #F8FAFC; }
            #statusPill {
                background-color: #1E293B; border-radius: 10px;
                padding: 6px 12px; margin-left: 8px; font-size: 12px;
            }
            QGroupBox {
                background-color: #1E293B; border: 1px solid #334155;
                border-radius: 10px; margin-top: 10px; padding: 10px; font-weight: bold;
            }
            QGroupBox::title { subcontrol-origin: margin; left: 10px; padding: 0 4px; color: #94A3B8; }
            QPushButton {
                background-color: #3B82F6; color: white; border: none;
                border-radius: 8px; padding: 10px; font-weight: bold;
            }
            QPushButton:hover { background-color: #2563EB; }
            QPushButton:pressed { background-color: #1D4ED8; }
            QListWidget, QTextEdit, QLineEdit {
                background-color: #0F172A; border: 1px solid #334155;
                border-radius: 6px; padding: 6px;
            }
            QListWidget::item:selected { background-color: #3B82F6; }
            #predictionLabel { font-size: 26px; font-weight: bold; padding: 10px; }
            QProgressBar {
                border: 1px solid #334155; border-radius: 6px; text-align: center;
                background-color: #0F172A; color: white;
            }
            QProgressBar::chunk { background-color: #3B82F6; border-radius: 6px; }
            QStatusBar { background-color: #1E293B; color: #94A3B8; }
        """)

    # ------------------------------------------------------------------
    # Model loading
    # ------------------------------------------------------------------
    def load_model(self):
        folder = QFileDialog.getExistingDirectory(self, "Select saved BERT model folder")
        if not folder:
            return
        try:
            self.tokenizer = BertTokenizerFast.from_pretrained(folder)
            self.model = BertForSequenceClassification.from_pretrained(folder).to(self.device)
            self.model.eval()

            label_map_path = os.path.join(folder, "label_map.json")
            if os.path.exists(label_map_path):
                with open(label_map_path) as f:
                    raw_map = json.load(f)
                self.id2label = {int(k): v for k, v in raw_map.items()}
            else:
                # fall back to config's id2label if present
                self.id2label = {i: str(l) for i, l in self.model.config.id2label.items()}

            model_name = os.path.basename(folder.rstrip("/"))
            self.model_status_label.setText(f"Model: {model_name} ✔")
            self.statusBar().showMessage(f"Model loaded successfully from: {folder}")
        except Exception as e:
            QMessageBox.critical(self, "Model Load Error", f"Failed to load model:\n{e}")
            self.statusBar().showMessage("Model failed to load.")

    # ------------------------------------------------------------------
    # Dataset loading
    # ------------------------------------------------------------------
    def load_dataset(self):
        path, _ = QFileDialog.getOpenFileName(self, "Select dataset CSV", "", "CSV Files (*.csv)")
        if not path:
            return
        try:
            df = pd.read_csv(path)
            self.text_col = next((c for c in TEXT_COL_CANDIDATES if c in df.columns), None)
            if self.text_col is None:
                raise ValueError(
                    f"CSV must contain a text column, one of {TEXT_COL_CANDIDATES}. "
                    f"Found columns: {list(df.columns)}"
                )
            self.df = df
            self.tweet_list.clear()
            for text in df[self.text_col].astype(str).tolist():
                self.tweet_list.addItem(text)

            dataset_name = os.path.basename(path)
            self.dataset_status_label.setText(f"Dataset: {dataset_name} ✔")
            n_classes = ""
            for label_col in ["sentiment", "label", "Sentiment", "Label"]:
                if label_col in df.columns:
                    n_classes = f"\nClasses: {', '.join(sorted(df[label_col].astype(str).unique()))}"
                    break
            self.dataset_info_label.setText(
                f"File: {dataset_name}\nNumber of tweets: {len(df)}{n_classes}"
            )
            self.statusBar().showMessage(f"Dataset loaded successfully: {path}")
        except Exception as e:
            QMessageBox.critical(self, "Dataset Load Error", f"Failed to load dataset:\n{e}")
            self.statusBar().showMessage("Dataset failed to load.")

    def filter_tweets(self, query):
        if self.df is None:
            return
        self.tweet_list.clear()
        texts = self.df[self.text_col].astype(str).tolist()
        for text in texts:
            if query.lower() in text.lower():
                self.tweet_list.addItem(text)

    # ------------------------------------------------------------------
    # Prediction
    # ------------------------------------------------------------------
    def on_tweet_clicked(self, item):
        text = item.text()
        self.selected_tweet_view.setPlainText(text)
        self.run_prediction(text)

    def predict_manual(self):
        text = self.manual_input.toPlainText().strip()
        if not text:
            QMessageBox.warning(self, "Empty Input", "Please type a sentence first.")
            return
        self.selected_tweet_view.setPlainText(text)
        self.run_prediction(text)

    def run_prediction(self, text):
        if self.model is None or self.tokenizer is None:
            QMessageBox.warning(self, "No Model Loaded", "Please load a trained model first.")
            return
        try:
            inputs = self.tokenizer(
                text, return_tensors="pt", truncation=True, padding=True, max_length=64
            ).to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs)
                probs = softmax(outputs.logits, dim=1).squeeze(0)
                conf, pred_id = torch.max(probs, dim=0)

            label = self.id2label.get(int(pred_id.item()), str(pred_id.item()))
            confidence_pct = conf.item() * 100

            color = SENTIMENT_COLORS.get(label.lower(), "#3B82F6")
            emoji = SENTIMENT_EMOJI.get(label.lower(), "")
            self.pred_label.setText(f"{emoji}  {label.upper()}")
            self.pred_label.setStyleSheet(f"color: {color}; font-size: 26px; font-weight: bold;")
            self.confidence_label.setText(f"Confidence: {confidence_pct:.2f}%")
            self.confidence_bar.setValue(int(confidence_pct))

            self.statusBar().showMessage(f"Prediction complete: {label.upper()} ({confidence_pct:.2f}%)")
        except Exception as e:
            QMessageBox.critical(self, "Prediction Error", f"Failed to run prediction:\n{e}")


def main():
    app = QApplication(sys.argv)
    window = SentimentApp()
    window.show()
    sys.exit(app.exec_())


if __name__ == "__main__":
    main()
