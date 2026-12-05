"""Геометрический и топологический отбор синтетических точек."""

import numpy as np
from persim import bottleneck
from ripser import ripser
from scipy.spatial import cKDTree

GEOM_K, GEOM_RADIUS_FACTOR = 3, 1.5
PH_CHECK_EVERY = 6


def finite_diagram(points, dimension=1): # points is array of coordinates
    bars = ripser(points, maxdim=dimension, coeff=2)["dgms"][dimension]
    return bars[np.isfinite(bars).all(axis=1)] # return size of birth and death: диаграмма персистентности


def significant(bars, minimum):
    return bars[(bars[:, 1] - bars[:, 0]) >= minimum] # which interval is important: 
                                                      # bars[:, 1] - bars[:, 0] count lifetime (death - birth), 
                                                      # for each str 


def lifetimes(bars):
    return np.sort(bars[:, 1] - bars[:, 0])[::-1] # count lifetime and sorting decrease
                                                  # -> return lifetime of the most stable cycle

def diagram_distance(first, second):
    if len(first) and len(second):
        return float(bottleneck(first, second)) # return bottleneck distance 
    bars = first if len(first) else second # if source cycle is dead, comparison with point birth = death
    return float(lifetimes(bars).max(initial=0) / 2)


def geometry_reference(minority):
    if len(minority) < 2:
        return np.inf, 0.0
    k = min(GEOM_K, len(minority) - 1) # count nearest neighbours
    distances = cKDTree(minority).query(minority, k=k + 1)[0] # find NN, k = k + 1 means, that we have dist0 
                                                              #for current point and dist1,2 for neighbours
    return np.median(distances[:, 1]), GEOM_RADIUS_FACTOR * np.median(distances[:, k]) # spacing = median distance between point and neighours
                                                                                       # radius = further neighbour * 1.5


def topology_filter(original, candidates, target, spacing, reference, tau):
    # здесь идея такая, что надо найти столько синтетики до target-a,
    # чтобы H1 нового облака отличалась <= tau
    accepted = [] # accepted synt. points

    def try_add(group):
        cloud = np.vstack([original, *accepted, group]) # build trial cloud 
        diagram = significant(finite_diagram(cloud), spacing) # count intervals H1, leaving >= spacing
        distance = diagram_distance(reference, diagram) # сопоставляем с текущей диаграммой

        if distance <= tau: # решаем судьбу группы: если <= tau - принимаем group
            accepted.extend(group)
            return True

        return False

    cursor = 0

    while cursor < len(candidates) and len(accepted) < target:
        remaining = target - len(accepted)
        size = min(PH_CHECK_EVERY, remaining)
        group = candidates[cursor:cursor + size]
        cursor += len(group)

        if try_add(group):
            continue

        if len(group) > 1:
            for point in group:
                try_add(point[None, :])

    return np.asarray(accepted).reshape(-1, original.shape[1])