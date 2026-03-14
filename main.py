from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

sentences = [
    "dog",
    "cat",
    "wolf",
    "pizza",
    "burger",
    "fries",
    "chips",
    "pasta",
    "France",
    "Germany",
    "Italy",
    "USA"
]

# Generate embeddings
embeddings = model.encode(sentences)

# Reduce 384 dimensions → 2 dimensions
pca = PCA(n_components=2)
reduced = pca.fit_transform(embeddings)

# Plot results
for i, sentence in enumerate(sentences):
    x, y = reduced[i]
    plt.scatter(x, y)
    plt.text(x + 0.02, y + 0.02, sentence)

plt.title("Embedding Visualization (PCA)")
plt.show()