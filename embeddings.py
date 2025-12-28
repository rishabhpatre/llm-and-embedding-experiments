import gensim.downloader as api
import numpy as np
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd

model = api.load("glove-wiki-gigaword-50")

# Word Embeddings
words = ["king", "apple", "computer"]

print("SECTION C.1 - Word Embeddings\n")
for w in words:
    vec = model[w]
    print(f"{w} - first 10 values:", np.round(vec[:10], 4))
    for sim, score in model.most_similar(w, topn=5):
        print(f"  {sim}: {score:.3f}")
    print()

# Sentence Embeddings
sentences = [
    "AI improves medical diagnosis",
    "Machine learning models learn from data",
    "AI is used in customer support systems",
    "Neural networks power modern AI applications",
    "Artificial intelligence helps automate tasks",
]

def sentence_vector(sentence):
    vectors = [model[w.lower()] for w in sentence.split() if w.lower() in model]
    return np.mean(vectors, axis=0)

sentence_vectors = [sentence_vector(s) for s in sentences]
similarity = cosine_similarity(sentence_vectors)

df = pd.DataFrame(
    similarity,
    index=[f"S{i+1}" for i in range(5)],
    columns=[f"S{i+1}" for i in range(5)]
)

print("SECTION C.2 - Sentence Similarity Matrix\n")
print(df.round(3))
