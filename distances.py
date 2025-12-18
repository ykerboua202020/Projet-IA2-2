import numpy as np
from scipy.spatial import distance

def get_distance(v1, v2, metric_name):
    v1 = np.array(v1)
    v2 = np.array(v2)
    
    if metric_name == 'Euclidienne':
        return distance.euclidean(v1, v2)
    elif metric_name == 'Manhattan':
        return distance.cityblock(v1, v2)
    elif metric_name == 'Tchebychev':
        return distance.chebyshev(v1, v2)
    elif metric_name == 'Canberra':
        return distance.canberra(v1, v2)
    else:
        return distance.euclidean(v1, v2)