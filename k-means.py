import sys
import numpy as np
from pyspark import SparkConf, SparkContext

def get_datapoints(filePath):
    with open(filePath, "r") as f:
        all_points = [list(map(float, line.split())) for line in f if line.strip()]
    all_points = np.array(all_points)

    return all_points

def initialization(all_points, k):
    # Farthest-first: start with the first point, then repeatedly add the point
    # whose distance to its nearest chosen centroid is the largest.
    centroids = np.empty((k, all_points.shape[1]))
    centroids[0, :] = all_points[0]
    nearest = np.linalg.norm(all_points - all_points[0], axis=1)
    for i in range(1, k):
        index = int(np.argmax(nearest))
        centroids[i, :] = all_points[index]
        nearest = np.minimum(nearest, np.linalg.norm(all_points - all_points[index], axis=1))

    return centroids

def closestCentroid(x, centroids):
    diff = np.linalg.norm(np.array(x) - centroids, axis=1)
    closestCentroid_ = np.argmin(diff)
    return int(closestCentroid_)

def findDiameter(cluster):
    # Largest distance between any two points of the cluster.
    cluster = np.array(cluster)
    diameter = 0.0
    for i in range(len(cluster)):
        diff = np.linalg.norm(cluster - cluster[i], axis=1)
        diameter = max(diameter, float(np.max(diff)))

    return diameter


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("Usage: spark-submit k-means.py <points_file> <k>", file=sys.stderr)
        sys.exit(1)

    filePath = sys.argv[1]
    k = int(sys.argv[2])

    allPoints = get_datapoints(filePath)
    distinctPoints = len(np.unique(allPoints, axis=0))
    if not 1 <= k <= distinctPoints:
        print("k must be between 1 and the number of distinct points (%d)" % distinctPoints, file=sys.stderr)
        sys.exit(1)

    conf = SparkConf()
    sc = SparkContext(conf=conf)

    centroids = initialization(allPoints, k)
    centroidsBRC = sc.broadcast(centroids)

    dataset = sc.parallelize(allPoints.tolist())
    assigned = dataset.map(lambda point: (closestCentroid(point, centroidsBRC.value), point))
    groupedClusters = assigned.groupByKey()\
        .map(lambda x : (x[0], list(x[1])))
    diameters = groupedClusters.map(lambda x: findDiameter(x[1])).collect()

    averageDiameter = float(np.mean(np.array(list(diameters))))
    print(averageDiameter)

    sc.stop()
