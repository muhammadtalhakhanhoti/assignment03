"""
generate_dataset.py
--------------------
Builds a labeled Twitter-style sentiment dataset (CSV with 'text' and 'sentiment'
columns) since no real dataset was supplied for this assignment.

IMPORTANT: This produces SYNTHETIC tweets assembled from templates + vocabulary
lists, not scraped real tweets. It exists so the rest of the pipeline
(train_bert.py, app.py) has something concrete to run against out of the box.

For a real submission, replace dataset/twitter_sentiment.csv with a genuine
Twitter sentiment dataset such as:
  - Sentiment140            https://www.kaggle.com/datasets/kazanova/sentiment140
  - Twitter US Airline Sentiment  https://www.kaggle.com/datasets/crowdflower/twitter-airline-sentiment
as long as the final CSV has a text column and a sentiment column (values:
positive / negative / neutral), train_bert.py and app.py will work unchanged.
"""

import random
import csv
import os

random.seed(42)

SUBJECTS = [
    "the new update", "this app", "my flight today", "the customer service",
    "this movie", "the weather today", "my new phone", "this restaurant",
    "the football match", "the concert last night", "this book", "the traffic",
    "my internet connection", "the delivery service", "this game", "the meeting",
    "the new album", "my laptop", "the hotel room", "this course",
    "the presentation", "the software update", "my order", "the show",
    "the vacation", "this website", "the product", "the support team",
    "the class today", "the new feature",
]

POSITIVE_TEMPLATES = [
    "I absolutely love {s}, it works really well!",
    "{s} exceeded my expectations, amazing experience.",
    "Just tried {s} and I'm impressed, highly recommend!",
    "{s} made my day so much better, thank you!",
    "Wow, {s} is fantastic, best decision ever.",
    "Really happy with {s}, everything went smoothly.",
    "{s} is incredible, can't stop smiling about it.",
    "Big thanks to everyone behind {s}, well done!",
    "{s} was a pleasant surprise, loved every bit of it.",
    "Honestly {s} is amazing, 10/10 would recommend.",
    "So grateful for {s}, it made things so much easier.",
    "{s} is the best thing that happened to me today!",
]

NEGATIVE_TEMPLATES = [
    "{s} is so slow and keeps crashing, so frustrating.",
    "Worst experience with {s} today, never again.",
    "I'm really disappointed with {s}, total waste of time.",
    "{s} broke down again, this is unacceptable.",
    "Terrible service from {s}, would not recommend at all.",
    "{s} ruined my whole day, absolutely furious.",
    "Nothing works properly with {s}, so annoying.",
    "{s} is a complete disaster, avoid at all costs.",
    "I regret trying {s}, such a letdown.",
    "{s} keeps failing and support is useless.",
    "Extremely unhappy with {s}, this needs to be fixed.",
    "{s} was a nightmare from start to finish.",
]

NEUTRAL_TEMPLATES = [
    "{s} was okay, nothing special about it.",
    "Not sure how I feel about {s}, still deciding.",
    "{s} happened today, just a regular day I guess.",
    "{s} was fine, could be better, could be worse.",
    "Just finished {s}, moving on with my day.",
    "{s} is what it is, no strong opinion either way.",
    "Had {s} today, pretty average overall.",
    "{s} seems standard, nothing to write home about.",
    "Attended {s}, it was neither good nor bad.",
    "{s} is scheduled for tomorrow, will see how it goes.",
    "Read about {s} online, still forming an opinion.",
    "{s} came up in conversation today, quite ordinary.",
]

EMOJIS_POS = ["", " 😊", " 🎉", " ❤️", " 👍", ""]
EMOJIS_NEG = ["", " 😡", " 😞", " 👎", " 🤦", ""]
EMOJIS_NEU = ["", " 🤔", " ", "", "", ""]

HASHTAGS = ["", " #life", " #today", " #thoughts", " #update", "", "", ""]


def build_rows(n_per_class=1200):
    rows = []
    for _ in range(n_per_class):
        s = random.choice(SUBJECTS)
        text = random.choice(POSITIVE_TEMPLATES).format(s=s)
        text += random.choice(EMOJIS_POS) + random.choice(HASHTAGS)
        rows.append((text.strip(), "positive"))

    for _ in range(n_per_class):
        s = random.choice(SUBJECTS)
        text = random.choice(NEGATIVE_TEMPLATES).format(s=s)
        text += random.choice(EMOJIS_NEG) + random.choice(HASHTAGS)
        rows.append((text.strip(), "negative"))

    for _ in range(n_per_class):
        s = random.choice(SUBJECTS)
        text = random.choice(NEUTRAL_TEMPLATES).format(s=s)
        text += random.choice(EMOJIS_NEU) + random.choice(HASHTAGS)
        rows.append((text.strip(), "neutral"))

    random.shuffle(rows)
    return rows


def main():
    out_dir = os.path.join(os.path.dirname(__file__), "dataset")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "twitter_sentiment.csv")

    rows = build_rows(n_per_class=1200)
    # de-duplicate exact repeats while keeping class balance reasonably intact
    seen = set()
    unique_rows = []
    for text, label in rows:
        key = (text, label)
        if key not in seen:
            seen.add(key)
            unique_rows.append((text, label))

    with open(out_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "sentiment"])
        writer.writerows(unique_rows)

    print(f"Wrote {len(unique_rows)} rows to {out_path}")
    counts = {}
    for _, label in unique_rows:
        counts[label] = counts.get(label, 0) + 1
    print("Class distribution:", counts)


if __name__ == "__main__":
    main()
