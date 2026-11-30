# K-Means Clustering using Spark

A PySpark job that clusters a 58-dimensional dataset with **farthest-point initialization** and reports the **average cluster diameter** for a given number of clusters `k`. Running it for several values of `k` gives a simple way to see how cluster tightness changes as `k` grows and to pick a good `k` (the "elbow").

---

## Table of contents

- [How it works](#how-it-works)
- [Repository structure](#repository-structure)
- [Dataset](#dataset)
- [Getting started](#getting-started)
- [Output](#output)
- [Choosing k](#choosing-k)
- [Code walkthrough](#code-walkthrough)
- [Limitations](#limitations)
- [Ideas for improvement](#ideas-for-improvement)

---

## How it works

```
kmeans.txt ──► load points (NumPy) ──► pick k initial centroids (farthest-point)
                                                │
                                                ▼ broadcast to workers
                     Spark RDD of points ──► assign each point to closest centroid
                                                │
                                                ▼ groupByKey
                                         clusters ──► diameter of each cluster
                                                │
                                                ▼ collect + mean
                                       average diameter (printed)
```

1. **Load** every line of the input file as a vector of floats.
2. **Initialize centroids** on the driver with the farthest-first heuristic:
   - the first centroid is the first point in the file,
   - each next centroid is the point whose distance to its *nearest* already-chosen centroid is the largest.

   This spreads the starting centroids across the data and avoids picking two centroids that are close together.
3. **Broadcast** the centroids to every Spark worker.
4. **Assign** every point to its closest centroid (Euclidean distance) with a `map`.
5. **Group** points by cluster with `groupByKey`.
6. **Measure** each cluster's **diameter**: the largest Euclidean distance between any two of its points.
7. **Average** the diameters across all `k` clusters and print the result.

> Note: the job performs a single assignment pass with the initial centroids. It does not iterate (re-compute centroids and re-assign) until convergence like full Lloyd's k-means. The focus is on comparing how well-spread initial centroids partition the data for different `k`.

---

## Repository structure

```
k-means-clustering-using-spark/
├── k-means.py    # PySpark job
├── kmeans.txt    # Sample dataset: 4,601 points x 58 dimensions
└── README.md
```

---

## Dataset

`kmeans.txt` has **4,601 rows**, one point per line, with **58 space-separated numeric values** per row:

```
0 0 0 0 0.75 0 0 ... 1.833 12 77 0
0.84 0 0 0 0 0 0 ... 3.34 7 167 0
```

The data matches the shape of the UCI **Spambase** dataset (57 word/character frequency and capital-run-length features plus a 0/1 label in the last column). The script treats all 58 columns as coordinates.

To use your own data, provide a whitespace-separated file with one point per line. The dimension is currently hard-coded to `58` in `initialization()`, so change that value (or replace it with `all_points.shape[1]`) for other datasets.

---

## Getting started

### Requirements

- Python 3.x
- [Apache Spark](https://spark.apache.org/downloads.html) with PySpark
- NumPy

```bash
pip install pyspark numpy
```

### Run

```bash
git clone https://github.com/klarkent2022/k-means-clustering-using-spark.git
cd k-means-clustering-using-spark
```

With `spark-submit`:

```bash
spark-submit k-means.py kmeans.txt 10
```

Or with plain Python (PySpark runs a local Spark instance):

```bash
python3 k-means.py kmeans.txt 10
```

### Arguments

| Position | Name | Description |
|---------:|------|-------------|
| 1 | `filePath` | Path to the input points file |
| 2 | `k` | Number of clusters |

---

## Output

A single number: the average diameter of the `k` clusters.

```
<average diameter as a float>
```

Spark also writes its usual logs to stderr. To hide most of them, add `sc.setLogLevel("ERROR")` after the `SparkContext` is created.

---

## Choosing k

Run the job for a range of `k` values and compare the outputs:

```bash
for k in 1 2 4 8 16; do
  echo -n "k=$k  "
  spark-submit k-means.py kmeans.txt $k 2>/dev/null
done
```

The average diameter drops as `k` grows, because clusters get smaller. Look for the point where it stops dropping quickly: increasing `k` beyond that adds clusters without making them much tighter. A common approach is to double `k` until the improvement is small, then search between the last two values.

---

## Code walkthrough

| Function | Runs on | Purpose |
|----------|---------|---------|
| `get_datapoints(filePath)` | Driver | Reads the file into a NumPy array of shape `(n, 58)` |
| `initialization(all_points, k)` | Driver | Picks `k` centroids with the farthest-first heuristic |
| `closestCentroid(x, centroids)` | Workers | Returns the index of the nearest centroid for one point |
| `findDiameter(cluster)` | Workers | Returns the maximum pairwise distance inside one cluster |

Spark pipeline:

```python
dataset   = sc.parallelize(allPoints.tolist())
assigned  = dataset.map(lambda p: (closestCentroid(p, centroidsBRC.value), p))
clusters  = assigned.groupByKey().map(lambda x: (x[0], list(x[1])))
diameters = clusters.map(lambda x: findDiameter(x[1])).collect()
```

---

## Limitations

- **Single pass.** Centroids are not updated after the assignment step.
- **Driver-side initialization.** Choosing centroids runs on the driver over the full dataset (`O(k x n)` distance computations), so it does not scale to data that does not fit in memory.
- **Quadratic diameter.** `findDiameter` compares every point with every other point in a cluster (`O(m^2)` per cluster of size `m`), and `groupByKey` pulls whole clusters into a single worker.
- **Hard-coded dimension** of 58 in `initialization`.
- The label column (if present) is used as a feature.

---

## Ideas for improvement

- Add a Lloyd's iteration loop (recompute means with `reduceByKey`, re-broadcast, repeat until centroids stop moving).
- Use k-means++ or k-means|| for scalable, randomized initialization.
- Infer the dimension from the data instead of hard-coding it.
- Report other metrics too, such as within-cluster sum of squares or average distance to centroid.
- Compare against `pyspark.ml.clustering.KMeans` as a baseline.

---

## References

- J. Leskovec, A. Rajaraman, J. D. Ullman, *Mining of Massive Datasets*, Chapter 7: Clustering.
- [UCI Machine Learning Repository: Spambase](https://archive.ics.uci.edu/dataset/94/spambase)
- [PySpark RDD documentation](https://spark.apache.org/docs/latest/rdd-programming-guide.html)
