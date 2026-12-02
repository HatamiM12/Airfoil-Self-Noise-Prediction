import math

def entropy(pos, neg):
    total = pos + neg
    if pos == 0 or neg == 0:
        return 0
    p_pos = pos / total
    p_neg = neg / total
    h = -(p_pos * math.log2(p_pos) + p_neg * math.log2(p_neg))
    return h

def gain(parent, left, right):
    n_parent = parent[0] + parent[1]     # parent is a pair like (9, 5)
    n_left = left[0] + left[1]
    n_right = right[0] + right[1]

    h_parent = entropy(parent[0], parent[1])
    h_left = entropy(left[0] , left[1])
    h_right = entropy(right[0] , right[1])
    weighted = (n_left / n_parent) * h_left + (n_right / n_parent) * h_right
    return h_parent - weighted
