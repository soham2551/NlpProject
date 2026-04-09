import pandas as pd
import re
import nltk
import seaborn as sns
import matplotlib.pyplot as plt

from nltk.corpus import stopwords
from wordcloud import WordCloud

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.model_selection import cross_val_score, cross_val_predict
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import confusion_matrix, classification_report

nltk.download('stopwords')

data = pd.read_csv("dataset.csv")

print("\nSample Data:")
print(data.head())
stop_words = set(stopwords.words('english'))

def preprocess(text):
    text = text.lower()
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    words = text.split()
    words = [w for w in words if w not in stop_words]
    return " ".join(words)

data["clean_review"] = data["review"].apply(preprocess)

print("\nPreprocessed Data:")
print(data.head())

plt.figure()
sns.countplot(x="sentiment", data=data)
plt.title("Sentiment Distribution")
plt.xlabel("Sentiment")
plt.ylabel("Number of Reviews")
plt.show()

all_words = " ".join(data["clean_review"])

wordcloud = WordCloud(width=800, height=400, background_color="white").generate(all_words)

plt.figure()
plt.imshow(wordcloud)
plt.axis("off")
plt.title("Word Cloud of Reviews")
plt.show()
vectorizer = CountVectorizer()

X = vectorizer.fit_transform(data["clean_review"])
y = data["sentiment"]
model = MultinomialNB()

scores = cross_val_score(model, X, y, cv=5)

print("\nCross Validation Accuracy:", scores.mean())
y_pred = cross_val_predict(model, X, y, cv=5)

cm = confusion_matrix(y, y_pred)

print("\nConfusion Matrix:")
print(cm)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues",
            xticklabels=["Negative","Positive"],
            yticklabels=["Negative","Positive"])

plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

print("\nClassification Report:\n")
print(classification_report(y, y_pred))
