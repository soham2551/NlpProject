import gensim.downloader as api
from numpy import dot
from numpy.linalg import norm

print("Loading Word2Vec model...")

model = api.load("word2vec-google-news-300")

print("Model loaded successfully!")
def cosine_similarity(word1, word2):
    vec1 = model[word1]
    vec2 = model[word2]
    similarity = dot(vec1, vec2) / (norm(vec1) * norm(vec2))
    return similarity

pairs = [
    ("king", "queen"),
    ("doctor", "nurse"),
    ("car", "tree")
]

print("\nWord Similarity Results:\n")

for w1, w2 in pairs:
    sim = cosine_similarity(w1, w2)
    print(f"Similarity between '{w1}' and '{w2}' : {sim:.4f}")
