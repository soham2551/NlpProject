# 🐦 TweetSense — Twitter NLP Sentiment Chatbot
### Q4: Chatbot using NLP | Python Assignment

---

## 📁 Project Structure

```
twitter_sentiment_chatbot/
│
├── chatbot.py              ← Main chatbot (run this for interactive chat)
├── sample_conversations.py ← Pre-built demo conversations
├── requirements.txt        ← Python dependencies
└── README.md               ← This file
```

---

## ⚙️ Setup & Installation

### Step 1 — Create a virtual environment (recommended)
```bash
python -m venv venv
# Windows:
venv\Scripts\activate
# Mac/Linux:
source venv/bin/activate
```

### Step 2 — Install dependencies
```bash
pip install -r requirements.txt
```

### Step 3 — Run the interactive chatbot
```bash
python chatbot.py
```

### Step 4 — Run sample conversations demo
```bash
python sample_conversations.py
```

---

## 💬 How to Use the Chatbot

| Input | What it does |
|-------|-------------|
| `Hello` | Greets and shows menu |
| `What is sentiment analysis?` | Explains the concept |
| `What is tokenization?` | Explains tokenization with code |
| `What are stopwords?` | Explains stopword removal |
| `Explain stemming vs lemmatization` | Compares both with code |
| `What is TF-IDF?` | Explains TF-IDF with code |
| `What are word embeddings?` | Explains Word2Vec, BERT, GloVe |
| `AI applications in Twitter` | Lists 10 real-world AI/NLP uses |
| `Show Python code` | Full preprocessing pipeline code |
| `analyze: <your tweet text>` | **Live sentiment analysis!** |
| `quit` / `exit` | Exit the chatbot |

---

## 🧠 NLP Pipeline Used

```
Raw Tweet
    │
    ▼
1. Lowercasing          → "I Love NLP" → "i love nlp"
    │
    ▼
2. Noise Removal        → Remove URLs, @mentions, #symbols, punctuation
    │
    ▼
3. Tokenization         → "i love nlp" → ["i", "love", "nlp"]
    │
    ▼
4. Stopword Removal     → ["i", "love", "nlp"] → ["love", "nlp"]
    │
    ▼
5. Lemmatization        → ["loving", "tweets"] → ["love", "tweet"]
    │
    ▼
6. TF-IDF Vectorization → Numeric feature matrix for intent matching
    │
    ▼
7. TextBlob Sentiment   → Polarity score → POSITIVE / NEGATIVE / NEUTRAL
```

---

## 📦 Libraries Used

| Library | Purpose |
|---------|---------|
| `nltk` | Tokenization, stopwords, stemming, lemmatization |
| `textblob` | Sentiment polarity & subjectivity scoring |
| `scikit-learn` | TF-IDF vectorization, cosine similarity |
| `numpy` | Array operations for similarity scores |
| `re` | Regex for text cleaning |

---

## 📊 Sample Output

```
You: analyze: I absolutely love this new Twitter feature!

Bot: 🔍 Sentiment Analysis Result
━━━━━━━━━━━━━━━━━━━━━━━━━━━
Text     : "I absolutely love this new Twitter feature!"
Sentiment: ✅ POSITIVE 😊
Polarity : 0.625  (-1=very negative, +1=very positive)
Subjectiv: 0.6    (0=objective, 1=subjective)

📝 Preprocessed tokens:
  [absolutely, love, new, twitter, feature]
```
