
"""
Experiment 15 - Part B
HNSW Recall vs Latency
Runs without MongoDB using 20,000 synthetic vectors.
"""

import csv
import time

import chromadb
import matplotlib.pyplot as plt
import numpy as np

K = 10
EF_VALUES = [10, 20, 40, 80, 160, 320]

client = chromadb.EphemeralClient()


def exact_top_k(queries, vectors, k):
    scores = queries @ vectors.T
    return [set(np.argsort(-row)[:k]) for row in scores]


def measure(vectors, queries, ef):
    name = "tradeoff"

    try:
        client.delete_collection(name)
    except Exception:
        pass

    col = client.create_collection(
        name=name,
        configuration={
            "hnsw": {
                "space": "cosine",
                "max_neighbors": 16,
                "ef_construction": 100,
                "ef_search": ef
            }
        }
    )

    for start in range(0, len(vectors), 4000):
        block = vectors[start:start + 4000]
        col.add(
            ids=[str(i) for i in range(start, start + len(block))],
            embeddings=block.tolist()
        )

    t0 = time.perf_counter()
    result = col.query(
        query_embeddings=queries.tolist(),
        n_results=K
    )
    latency = (time.perf_counter() - t0) * 1000 / len(queries)

    truth = exact_top_k(queries, vectors, K)
    found = [set(int(i) for i in ids) for ids in result["ids"]]

    recall = np.mean([
        len(f & t) / K for f, t in zip(found, truth)
    ])

    client.delete_collection(name)
    return recall, latency


def run(vectors, queries):
    print(f"\nLarge synthetic index: {len(vectors)} vectors")
    print(f"Queries: {len(queries)}, Recall@{K}")

    t0 = time.perf_counter()
    exact_top_k(queries, vectors, K)
    exact_ms = (time.perf_counter() - t0) * 1000 / len(queries)

    print(f"Exact search: recall 1.000, {exact_ms:.3f} ms/query")

    rows = []

    for ef in EF_VALUES:
        recall, latency = measure(vectors, queries, ef)

        rows.append({
            "ef_search": ef,
            "recall_at_10": round(recall, 3),
            "ms_per_query": round(latency, 3)
        })

        print(
            f"HNSW ef_search={ef:<4} "
            f"recall={recall:.3f} "
            f"latency={latency:.3f} ms/query"
        )

    return rows, exact_ms


# PART 2: Generate 20,000 random vectors
print("Experiment 15: HNSW performance test")
print("MongoDB is not required for this experiment.")

rng = np.random.default_rng(0)

vectors = rng.normal(size=(20000, 384)).astype(np.float32)
vectors /= np.linalg.norm(vectors, axis=1, keepdims=True)

queries = rng.normal(size=(200, 384)).astype(np.float32)
queries /= np.linalg.norm(queries, axis=1, keepdims=True)

rows, exact_ms = run(vectors, queries)

print("\nSaving results...")

with open("hnsw_results.csv", "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)

x = [r["ms_per_query"] for r in rows]
y = [r["recall_at_10"] for r in rows]

plt.figure(figsize=(7, 4.5))
plt.plot(x, y, "o-", linewidth=2, label="Chroma HNSW")

for r in rows:
    plt.annotate(
        f"ef={r['ef_search']}",
        (r["ms_per_query"], r["recall_at_10"])
    )

plt.axvline(
    exact_ms,
    linestyle="--",
    label=f"Exact search ({exact_ms:.2f} ms)"
)

plt.xlabel("Latency (ms per query)")
plt.ylabel("Recall@10")
plt.title("HNSW Recall vs Latency (20,000 vectors)")
plt.ylim(0, 1.05)
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.savefig("recall_vs_latency.png", dpi=200)

print("\nExperiment 15 completed successfully!")
print("Saved hnsw_results.csv")
print("Saved recall_vs_latency.png")
