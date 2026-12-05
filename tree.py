import math
import random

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

def split_data(X, y, i, t):
    left_X  = [row for row in X if row[i] <= t]
    left_y  = [label for row, label in zip(X, y) if row[i] <= t]
    right_X = [row for row in X if row[i] > t]
    right_y = [label for row, label in zip(X, y) if row[i] > t]
    return left_X, left_y, right_X, right_y

def build(X, y, depth, max_depth):
    # stop: all labels equal, or the tree is deep enough
    if len(set(y)) == 1 or depth == max_depth:
        return  {"label":  max(set(y), key=y.count)}
    i, t, g = best_split(X, y)
    if g <= 0:
        return {"label": max(set(y), key=y.count)}
    left_X, left_y, right_X, right_y = split_data(X, y, i, t)
    return {
        "feature": i,
        "threshold": t,
        "left": build(left_X, left_y, depth + 1, max_depth),  
        "right": build(right_X, right_y, depth + 1, max_depth),  
    }

def predict_one(node, row):
    if "label" in node:
        return node["label"]
    if row[node["feature"]] <= node["threshold"]:
        return predict_one(node["left"], row)
    else:
        return predict_one(node["right"], row)

def predict(node, X):
    return [predict_one(node, row) for row in X]

def bootstrap_indices(n):
  indices = [random.randrange(n) for _ in range(n)]
  oob = [i for i in range(n) if i not in indices]
  return indices, oob

def train_forest(X, y, n_trees, max_depth):
    forest = []
    for _ in range(n_trees):
        indices, oob = bootstrap_indices(len(X))
        X_boot = [X[i] for i in indices]
        y_boot = [y[i] for i in indices]
        tree = build(X_boot, y_boot, 0, max_depth)
        forest.append((tree, oob))
    return forest

def forest_predict_one(forest, row):
    votes = [predict_one(tree, row) for tree, oob in forest]
    return max(set(votes), key=votes.count)

def forest_predict(forest, X):
    return [forest_predict_one(forest, row) for row in X]

def oob_score(forest, X, y):
    correct = 0
    counted = 0
    for i in range(len(X)):
        votes = [predict_one(tree, X[i]) for tree, oob in forest if i in oob]
        if len(votes) == 0:
            continue                      # this row was in every tree's sample
        pred = max(set(votes), key= votes.count)
        counted += 1
        if pred == y[i]:
          correct += 1
    return correct / counted

def accuracy(pred, true):
    return sum(1 for p, t in zip(pred, true) if p == t) / len(true)
