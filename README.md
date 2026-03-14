# Visualizing Text Embeddings with PCA

## Overview

Language models convert text into **high-dimensional vectors (embeddings)** that capture semantic meaning.

For example, the embedding model used in this example represents each sentence as a vector with **384 dimensions**.

Although these vectors are useful for computation, they cannot be easily visualized by humans.

To understand how embeddings organize meaning, we can apply **dimensionality reduction** techniques that project high-dimensional vectors into a lower-dimensional space.

This example demonstrates how to visualize sentence embeddings in **2D using Principal Component Analysis (PCA)**.

---

## What Is Dimensionality Reduction?

Dimensionality reduction is a technique used to transform high-dimensional data into fewer dimensions while preserving as much meaningful structure as possible.

Example:

```
384-dimensional embedding
↓
2-dimensional representation
```

Reducing dimensionality allows us to:

* visualize relationships between data points
* identify clusters
* explore structure in the embedding space

---

## Principal Component Analysis (PCA)

**Principal Component Analysis (PCA)** is one of the most widely used dimensionality reduction techniques.

PCA identifies the directions in the data that contain the **most variance** and projects the data onto those directions.

Conceptually:

1. Find the directions where the data varies the most.
2. Project the high-dimensional data onto those directions.

The result is a lower-dimensional representation that preserves important structure.

---

## Example

We embed a set of words belonging to different conceptual groups:

Animals:

```
dog
cat
wolf
```

Food:

```
pizza
burger
pasta
```

Countries:

```
France
Germany
Italy
```

After reducing the embeddings to two dimensions with PCA, similar concepts tend to **cluster together** in the visualization.

---

## Libraries Used

Sentence embeddings are generated using:

* sentence-transformers

Dimensionality reduction using:

* scikit-learn

Visualization using:

* Matplotlib

Embedding model:

```
all-MiniLM-L6-v2
```

---

## Installation

Install required dependencies:

```
pip install sentence-transformers scikit-learn matplotlib
```

---

## Running the Example

Execute:

```
python main.py
```

A 2D visualization will appear showing the relative positions of the embedded words.

Points with similar meaning tend to appear **closer together in the reduced space**.

---

## References

* Hugging Face
* sentence-transformers
* scikit-learn
* Matplotlib
