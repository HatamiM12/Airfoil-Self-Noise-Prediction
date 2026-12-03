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

def counts(labels):
    pos = sum(labels)
    neg = len(labels) - pos
    return pos, neg

def best_threshold(x, y):
    values = sorted(set(x))
    best_t = None
    best_g = -1
    for a, b in zip(values, values[1:]):
        t = (a + b) / 2
        left_y = [label for value, label in zip(x, y) if value <= t]
        right_y = [label for value, label in zip(x, y) if value > t]
        g = gain(counts(y), counts(left_y), counts(right_y))
        if g > best_g:
            best_g = g
            best_t = t
    return best_t, best_g


def best_split(X, y):
    best_i = None
    best_t = None
    best_g = -1
    for i in range(len(X[0])):
      col = [row[i] for row in X]    
      t, g = best_threshold(col, y)
      # TODO: if g is bigger than best_g, update best_i, best_t and best_g
      if g > best_g:
        best_g = g
        best_i = i
        best_t = t
    return best_i, best_t, best_g
