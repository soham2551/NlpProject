"""
sample_conversations.py
Demonstrates the TweetSense chatbot with pre-built sample conversations.
Run: python sample_conversations.py
"""

from chatbot import chat

DIVIDER = "─" * 55

def show_conversation(title: str, exchanges: list[tuple[str, str]]):
    print(f"\n{'═' * 55}")
    print(f"  📌 {title}")
    print('═' * 55)
    for user_msg, _ in exchanges:
        print(f"\n👤 You : {user_msg}")
        response = chat(user_msg)
        print(f"🤖 Bot : {response}")
        print(DIVIDER)

if __name__ == "__main__":
    print("\n" + "█" * 55)
    print("   TWEETSE NSE — Sample Conversations Demo")
    print("█" * 55)

    # ── Conversation 1: Greetings & Overview ──
    show_conversation("Greeting & Overview", [
        ("Hello!", ""),
    ])

    # ── Conversation 2: NLP Concepts ──
    show_conversation("NLP Concepts", [
        ("What is tokenization?", ""),
        ("What are stopwords?", ""),
        ("Explain stemming vs lemmatization", ""),
    ])

    # ── Conversation 3: Sentiment Analysis Concept ──
    show_conversation("Sentiment Analysis Concept", [
        ("What is sentiment analysis?", ""),
        ("What is TF-IDF?", ""),
    ])

    # ── Conversation 4: Live Sentiment Analysis ──
    show_conversation("Live Tweet Sentiment Analysis", [
        ("analyze: I absolutely love this new Twitter feature! It's amazing! 😍", ""),
        ("analyze: This is the worst app update ever. Everything is broken!", ""),
        ("analyze: The weather today is cloudy with a chance of rain.", ""),
        ("analyze: Just woke up. Not sure how I feel about Mondays.", ""),
    ])

    # ── Conversation 5: AI Applications ──
    show_conversation("AI Applications in Social Media", [
        ("What are AI applications in Twitter?", ""),
    ])

    # ── Conversation 6: Python Code ──
    show_conversation("Python Code Example", [
        ("Show me Python code for NLP preprocessing", ""),
    ])

    # ── Conversation 7: Word Embeddings ──
    show_conversation("Word Embeddings", [
        ("What are word embeddings?", ""),
    ])

    # ── Conversation 8: Farewell ──
    show_conversation("Farewell", [
        ("Thank you! Goodbye!", ""),
    ])

    print("\n" + "█" * 55)
    print("   ✅  All sample conversations completed!")
    print("█" * 55 + "\n")
