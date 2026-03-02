# TODO: Implement DBSCAN clustering from scratch

import numpy as np

class _Point:
    def __init__(self, coordinates, point_type, neighboring_points, cluster):
        self.coordinates = coordinates
        self.type = point_type     
        self.neighboring_points = neighboring_points
        self.cluster = cluster     


class DBSCAN:
    def __init__(self, eps=0.5, minpts=5):
        self.eps = eps
        self.minpts = minpts
        self.points = []
        self.n_clusters = 0

    def _euclidean_distance(self, x, p):
        neighbors = []
        for j, point in enumerate(x):
            dist = np.sqrt(np.sum((np.array(point) - np.array(p))**2))
            if dist <= self.eps: 
                neighbors.append(j)
        return neighbors

    def _expand_cluster(self, idx, cluster_id):
        cluster_members = self.points[idx].neighboring_points.copy()
        self.points[idx].cluster = cluster_id

        i = 0
        while i < len(cluster_members):
            neighbor_idx = cluster_members[i]
            pt = self.points[neighbor_idx]

            if pt.cluster == -1:          
                pt.cluster = cluster_id
                pt.type = 2               
            elif pt.cluster == 0:         
                pt.cluster = cluster_id
                pt.type = 1
                cluster_members.extend(pt.neighboring_points)
            i += 1

    def fit(self, X):
        X = np.asarray(X)
        self.points = []

        
        for data in X:
            neighbors = self._euclidean_distance(X, data)
            if len(neighbors) >= self.minpts:
                point_type = 1  
                cluster = 0      
            else:
                point_type = 0   
                cluster = -1     
            self.points.append(_Point(data, point_type, neighbors, cluster))

        cluster_id = 0
        for i, pt in enumerate(self.points):
            if pt.cluster == 0 and pt.type == 1: 
                cluster_id += 1
                self._expand_cluster(i, cluster_id)

        for pt in self.points:
            if pt.cluster == -1:
                pt.type = 3       # noise
                pt.cluster = -1

        self.n_clusters = cluster_id
        return self

    def predict(self):
        return [pt.cluster for pt in self.points]

    def fit_predict(self, X):
        self.fit(X)
        return self.predict()