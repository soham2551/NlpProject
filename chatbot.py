"""
Twitter Sentiment Analysis Chatbot
Q4 - NLP Chatbot using Intent-based + Sentiment Analysis
"""

import re
import nltk
from nltk.tokenize import word_tokenize
from nltk.corpus import stopwords
from nltk.stem import PorterStemmer, WordNetLemmatizer
from textblob import TextBlob
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# Download required NLTK data
def download_nltk_data():
    packages = ['punkt', 'stopwords', 'wordnet', 'averaged_perceptron_tagger',
                'punkt_tab', 'omw-1.4']
    for pkg in packages:
        try:
            nltk.download(pkg, quiet=True)
        except Exception:
            pass

download_nltk_data()

# ─────────────────────────────────────────────
#  NLP Preprocessing Pipeline
# ─────────────────────────────────────────────

stemmer = PorterStemmer()
lemmatizer = WordNetLemmatizer()

def preprocess(text: str, use_stemming: bool = False) -> list:
    """Full NLP preprocessing pipeline."""
    # 1. Lowercase
    text = text.lower()
    # 2. Remove URLs, mentions, hashtag symbols, special chars
    text = re.sub(r"http\S+|www\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#", "", text)
    text = re.sub(r"[^a-z\s]", "", text)
    # 3. Tokenize
    tokens = word_tokenize(text)
    # 4. Remove stopwords
    stop_words = set(stopwords.words("english"))
    tokens = [t for t in tokens if t not in stop_words and len(t) > 1]
    # 5. Stemming or Lemmatization
    if use_stemming:
        tokens = [stemmer.stem(t) for t in tokens]
    else:
        tokens = [lemmatizer.lemmatize(t) for t in tokens]
    return tokens

def preprocess_str(text: str) -> str:
    """Return preprocessed text as string."""
    return " ".join(preprocess(text))

# ─────────────────────────────────────────────
#  Sentiment Analysis
# ─────────────────────────────────────────────

def analyze_sentiment(text: str) -> dict:
    """Analyze sentiment using TextBlob."""
    blob = TextBlob(text)
    polarity = blob.sentiment.polarity        # -1.0 to 1.0
    subjectivity = blob.sentiment.subjectivity  # 0.0 to 1.0

    if polarity > 0.1:
        label = "POSITIVE 😊"
        emoji = "✅"
    elif polarity < -0.1:
        label = "NEGATIVE 😞"
        emoji = "❌"
    else:
        label = "NEUTRAL 😐"
        emoji = "➖"

    return {
        "label": label,
        "emoji": emoji,
        "polarity": round(polarity, 3),
        "subjectivity": round(subjectivity, 3),
        "tokens": preprocess(text),
    }

# ─────────────────────────────────────────────
#  Intent Knowledge Base
# ─────────────────────────────────────────────

INTENTS = {
    "greeting": {
        "patterns": ["hello", "hi", "hey", "good morning", "good afternoon", "howdy", "what's up"],
        "response": (
            "👋 Hello! I'm TweetSense — your Twitter NLP Chatbot.\n"
            "I can help you with:\n"
            "  • Sentiment analysis of tweets\n"
            "  • NLP concepts (tokenization, TF-IDF, embeddings, etc.)\n"
            "  • AI applications in social media\n"
            "  • Python code snippets for NLP tasks\n\n"
            "Try: 'analyze: I love this new feature!' or ask me anything NLP! 🚀"
        ),
    },
    "sentiment_analysis_concept": {
        "patterns": [
            "what is sentiment analysis", "explain sentiment analysis",
            "how does sentiment analysis work", "sentiment analysis definition",
            "what is opinion mining",
        ],
        "response": (
            "📊 Sentiment Analysis (Opinion Mining)\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "Sentiment analysis is an NLP technique that identifies the emotional tone\n"
            "behind a piece of text — typically classified as:\n\n"
            "  ✅ Positive  |  ❌ Negative  |  ➖ Neutral\n\n"
            "How it works (pipeline):\n"
            "  1. Text Preprocessing  → clean, tokenize, remove noise\n"
            "  2. Feature Extraction  → TF-IDF, word embeddings\n"
            "  3. Classification      → Lexicon-based or ML model\n"
            "  4. Output Score        → polarity + subjectivity\n\n"
            "Common tools: TextBlob, VADER, BERT, RoBERTa\n"
            "Use cases: Brand monitoring, election analysis, product reviews on Twitter."
        ),
    },
    "tokenization": {
        "patterns": [
            "what is tokenization", "explain tokenization", "how does tokenization work",
            "word tokenization", "tokenize",
        ],
        "response": (
            "🔤 Tokenization\n"
            "━━━━━━━━━━━━━━━\n"
            "Tokenization splits raw text into individual units called tokens.\n\n"
            "Example:\n"
            "  Input : 'I love NLP and Twitter!'\n"
            "  Output: ['I', 'love', 'NLP', 'and', 'Twitter', '!']\n\n"
            "Python code:\n"
            "  from nltk.tokenize import word_tokenize\n"
            "  tokens = word_tokenize('I love NLP and Twitter!')\n"
            "  print(tokens)\n\n"
            "Types:\n"
            "  • Word tokenization  → splits by words\n"
            "  • Sentence tokenization → splits by sentences\n"
            "  • Subword tokenization → used in BERT (WordPiece)"
        ),
    },
    "stopwords": {
        "patterns": [
            "what are stopwords", "explain stopwords", "remove stopwords",
            "stopword removal", "stop words",
        ],
        "response": (
            "🚫 Stopword Removal\n"
            "━━━━━━━━━━━━━━━━━━\n"
            "Stopwords are common words (the, is, at, a, an) that carry little\n"
            "meaning and are removed during preprocessing.\n\n"
            "Python code:\n"
            "  from nltk.corpus import stopwords\n"
            "  stop = set(stopwords.words('english'))\n"
            "  tokens = ['I', 'love', 'the', 'new', 'feature']\n"
            "  filtered = [w for w in tokens if w not in stop]\n"
            "  # Result: ['love', 'new', 'feature']\n\n"
            "Why it matters for tweets:\n"
            "  Removes noise so the model focuses on meaningful words like\n"
            "  'love', 'hate', 'amazing', 'terrible'."
        ),
    },
    "stemming_lemmatization": {
        "patterns": [
            "what is stemming", "what is lemmatization", "stemming vs lemmatization",
            "explain stemming", "explain lemmatization", "porter stemmer",
        ],
        "response": (
            "🌿 Stemming vs Lemmatization\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "Both reduce words to their root form.\n\n"
            "Stemming (faster, cruder):\n"
            "  'running' → 'run'   'happily' → 'happili'\n"
            "  from nltk.stem import PorterStemmer\n"
            "  PorterStemmer().stem('running')  # → 'run'\n\n"
            "Lemmatization (slower, accurate):\n"
            "  'running' → 'run'   'better' → 'good'\n"
            "  from nltk.stem import WordNetLemmatizer\n"
            "  WordNetLemmatizer().lemmatize('running', pos='v')  # → 'run'\n\n"
            "For Twitter sentiment: Lemmatization preferred — preserves meaning better."
        ),
    },
    "tfidf": {
        "patterns": [
            "what is tfidf", "explain tfidf", "tf-idf", "term frequency",
            "inverse document frequency", "feature extraction",
        ],
        "response": (
            "📐 TF-IDF (Term Frequency–Inverse Document Frequency)\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "TF-IDF measures how important a word is in a document\n"
            "relative to a corpus.\n\n"
            "Formula:\n"
            "  TF(t,d)  = (# times t appears in d) / (# words in d)\n"
            "  IDF(t)   = log(N / # docs containing t)\n"
            "  TF-IDF   = TF × IDF\n\n"
            "Python code:\n"
            "  from sklearn.feature_extraction.text import TfidfVectorizer\n"
            "  corpus = ['I love Twitter', 'Twitter is amazing', 'I hate bugs']\n"
            "  vec = TfidfVectorizer()\n"
            "  matrix = vec.fit_transform(corpus)\n"
            "  print(vec.get_feature_names_out())\n\n"
            "Used in sentiment analysis to weight emotionally strong words."
        ),
    },
    "word_embeddings": {
        "patterns": [
            "word embeddings", "word2vec", "glove", "what are embeddings",
            "explain word2vec", "fasttext", "bert embeddings",
        ],
        "response": (
            "🧠 Word Embeddings\n"
            "━━━━━━━━━━━━━━━━━━\n"
            "Word embeddings map words to dense numerical vectors in\n"
            "a continuous vector space, capturing semantic meaning.\n\n"
            "Popular models:\n"
            "  • Word2Vec  → predicts context words (Google, 2013)\n"
            "  • GloVe     → global co-occurrence statistics (Stanford)\n"
            "  • FastText  → subword-aware embeddings (Facebook)\n"
            "  • BERT      → contextual embeddings (Google, 2018)\n\n"
            "Key insight: 'king' - 'man' + 'woman' ≈ 'queen'\n\n"
            "Python (gensim Word2Vec):\n"
            "  from gensim.models import Word2Vec\n"
            "  model = Word2Vec(sentences, vector_size=100, window=5)\n"
            "  model.wv['happy']  # → 100-dim vector\n\n"
            "BERT is state-of-the-art for Twitter sentiment (context-aware)."
        ),
    },
    "ai_applications": {
        "patterns": [
            "ai applications", "applications of ai", "ai in twitter",
            "ai in social media", "nlp applications", "use cases of nlp",
            "real world nlp",
        ],
        "response": (
            "🤖 AI/NLP Applications in Twitter & Social Media\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            "1. 📊 Sentiment Analysis     → Brand reputation, stock prediction\n"
            "2. 📌 Topic Modeling (LDA)   → Trending topics, hashtag clustering\n"
            "3. 🤥 Fake News Detection    → Identifying misinformation\n"
            "4. 🧍 Named Entity Recog.    → Extracting people, orgs, places\n"
            "5. 💬 Chatbots               → Customer support automation\n"
            "6. 🌍 Machine Translation    → Multilingual tweet analysis\n"
            "7. 😂 Sarcasm Detection      → Irony-aware sentiment models\n"
            "8. 🔍 Spam Detection         → Filtering bot-generated content\n"
            "9. 📈 Trend Prediction       → Event detection from tweet volume\n"
            "10. 👤 User Profiling        → Demographic & interest analysis\n\n"
            "Tools: Tweepy (Twitter API), NLTK, spaCy, HuggingFace Transformers"
        ),
    },
    "python_code": {
        "patterns": [
            "show python code", "give me code", "sample code", "code example",
            "how to code", "python script", "implementation",
        ],
        "response": (
            "🐍 Complete Python NLP Preprocessing Pipeline\n"
            "━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n\n"
            "import re\n"
            "import nltk\n"
            "from nltk.tokenize import word_tokenize\n"
            "from nltk.corpus import stopwords\n"
            "from nltk.stem import WordNetLemmatizer\n"
            "from textblob import TextBlob\n\n"
            "def preprocess_tweet(text):\n"
            "    text = text.lower()\n"
            "    text = re.sub(r'http\\S+|@\\w+|#', '', text)\n"
            "    text = re.sub(r'[^a-z\\s]', '', text)\n"
            "    tokens = word_tokenize(text)\n"
            "    stop = set(stopwords.words('english'))\n"
            "    tokens = [t for t in tokens if t not in stop]\n"
            "    lemma = WordNetLemmatizer()\n"
            "    return [lemma.lemmatize(t) for t in tokens]\n\n"
            "def get_sentiment(text):\n"
            "    blob = TextBlob(text)\n"
            "    p = blob.sentiment.polarity\n"
            "    return 'POSITIVE' if p>0.1 else 'NEGATIVE' if p<-0.1 else 'NEUTRAL'\n\n"
            "tweet = 'I absolutely love this new Twitter feature! #amazing'\n"
            "print(preprocess_tweet(tweet))\n"
            "print(get_sentiment(tweet))"
        ),
    },
    "farewell": {
        "patterns": ["bye", "goodbye", "see you", "exit", "quit", "thanks", "thank you"],
        "response": "👋 Thanks for using TweetSense! Happy analyzing tweets! 🐦",
    },
}

# ─────────────────────────────────────────────
#  Intent Classifier (TF-IDF + Cosine Similarity)
# ─────────────────────────────────────────────

class IntentClassifier:
    def __init__(self, intents: dict):
        self.intents = intents
        self.vectorizer = TfidfVectorizer()
        self.intent_labels = []
        self.pattern_matrix = None
        self._build_index()

    def _build_index(self):
        all_patterns = []
        for intent, data in self.intents.items():
            for pat in data["patterns"]:
                all_patterns.append(preprocess_str(pat))
                self.intent_labels.append(intent)
        self.pattern_matrix = self.vectorizer.fit_transform(all_patterns)

    def predict(self, user_input: str, threshold: float = 0.15) -> str | None:
        vec = self.vectorizer.transform([preprocess_str(user_input)])
        scores = cosine_similarity(vec, self.pattern_matrix).flatten()
        best_idx = int(np.argmax(scores))
        if scores[best_idx] >= threshold:
            return self.intent_labels[best_idx]
        return None


classifier = IntentClassifier(INTENTS)

# ─────────────────────────────────────────────
#  Core Chat Function
# ─────────────────────────────────────────────

def is_analyze_request(text: str) -> bool:
    triggers = ["analyze:", "analyse:", "sentiment of", "what is the sentiment",
                "check sentiment", "classify:", "rate:"]
    lt = text.lower()
    return any(lt.startswith(t) or t in lt for t in triggers)

def extract_analyze_text(text: str) -> str:
    patterns = [r"(?:analyze|analyse|classify|rate):\s*(.+)",
                r"sentiment of\s+(.+)", r"what is the sentiment (?:of|for)\s+(.+)",
                r"check sentiment (?:of|for)?\s*(.+)"]
    for p in patterns:
        m = re.search(p, text, re.IGNORECASE)
        if m:
            return m.group(1).strip()
    return text

def chat(user_input: str) -> str:
    user_input = user_input.strip()
    if not user_input:
        return "Please type something! 😊"

    # Sentiment analysis request
    if is_analyze_request(user_input):
        target = extract_analyze_text(user_input)
        result = analyze_sentiment(target)
        tokens_str = ", ".join(result["tokens"][:8]) or "none after preprocessing"
        return (
            f"🔍 Sentiment Analysis Result\n"
            f"━━━━━━━━━━━━━━━━━━━━━━━━━━━\n"
            f"Text     : \"{target}\"\n"
            f"Sentiment: {result['emoji']} {result['label']}\n"
            f"Polarity : {result['polarity']}  (-1=very negative, +1=very positive)\n"
            f"Subjectiv: {result['subjectivity']}  (0=objective, 1=subjective)\n\n"
            f"📝 Preprocessed tokens:\n"
            f"  [{tokens_str}]\n\n"
            f"💡 TextBlob uses a lexicon-based approach — each word has a\n"
            f"   pre-assigned polarity score that gets averaged."
        )

    # Intent matching
    intent = classifier.predict(user_input)
    if intent:
        return INTENTS[intent]["response"]

    # Fallback
    return (
        "🤔 I'm not sure about that. Try asking:\n"
        "  • 'What is sentiment analysis?'\n"
        "  • 'Explain tokenization'\n"
        "  • 'What is TF-IDF?'\n"
        "  • 'AI applications in Twitter'\n"
        "  • 'analyze: your tweet text here'\n"
        "  • 'Show Python code'"
    )

# ─────────────────────────────────────────────
#  CLI Interface
# ─────────────────────────────────────────────

def run_chatbot():
    print("=" * 55)
    print("   🐦 TweetSense — Twitter NLP Sentiment Chatbot")
    print("=" * 55)
    print("Type 'quit' or 'exit' to stop.\n")
    print(chat("hello"))
    print()

    while True:
        try:
            user_in = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBot: 👋 Goodbye!")
            break

        if not user_in:
            continue
        if user_in.lower() in {"quit", "exit"}:
            print("Bot:", chat("bye"))
            break

        print(f"Bot: {chat(user_in)}\n")


if __name__ == "__main__":
    run_chatbot()
