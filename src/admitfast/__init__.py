"""Compact global admission policy for overload decisions.

The workload's ground-truth admit/reject rule is a *global* function of the
request features only -- the route/entity id carries no decision signal.  The
previous implementation instead built a separate depth-limited profile per
route and only retained the first ``CAPACITY`` routes; every route beyond that
table fell back to the constant answer ``0``.  At ten routes with dozens of
batches each the retained profiles were well trained and accuracy looked fine,
but with a hundred-plus routes and one or two batches per route the table
covered only a handful of routes and the rest collapsed onto one constant
conclusion (positive-class F1 below 0.20), while the serialized table barely
grew.

The fix is to pool every batch from every route into **one** small greedy
decision tree.  Because the policy is route-independent:

* quality is learned from all available rows instead of a handful of per-route
  fragments, so accuracy stays high as routes expand;
* the emitted bytes depend only on the tree depth, not on the number of routes,
  so the payload stays constant-size.

The on-wire format is a self-delimiting prefix code:

    HEADER (3 bytes "AF1") + feature_count (1 byte) + tree

    leaf node:    tag 0x00 + label (0/1)                -> 2 bytes
    internal node: tag 0x01 + feature (1 byte) +
                   threshold (1 byte) + left + right    -> 3 bytes + children

With ``MAX_DEPTH = 3`` a complete tree has at most 7 internal and 8 leaf nodes,
i.e. at most 4 + 7*3 + 8*2 = 41 bytes -- well under the 192-byte budget.
Serialization is canonical, so ``serialize(deserialize(data)) == data``.
"""

from __future__ import annotations

HEADER = b"AF1"
FORMAT_VERSION = 1

# The reference rule has at most three threshold tests on its longest path
# (feature 0 / feature 2 conjunction, then feature 3 on the fallback branch),
# so depth 3 can represent it exactly while capping the payload at 41 bytes.
MAX_DEPTH = 3

# A split is only accepted when each child keeps at least this many rows;
# this stops the greedy tree from chasing 2-4% label noise into tiny leaves.
MIN_LEAF = 4


# ---------------------------------------------------------------------------
# Tree learning (deterministic: feature order 0..n-1, strict gain improvement)
# ---------------------------------------------------------------------------


def _impurity(positives, total):
    if total == 0:
        return 0.0
    p = positives / total
    q = 1.0 - p
    return 1.0 - (p * p + q * q)


def _leaf_label(rows):
    positives = sum(1 for _feats, label in rows if label)
    # Majority vote; ties go to reject (0), matching the integer threshold
    # convention used by the workload generator.
    return 1 if positives * 2 > len(rows) else 0


def _best_split(rows, feature_count):
    """Return ``(feature, threshold)`` for the highest-Gini-gain split.

    ``threshold`` is the largest feature value routed to the left child, so
    the split predicate ``feats[feature] <= threshold`` partitions an
    integer-valued feature exactly at the observed boundary.
    """
    total = len(rows)
    total_pos = sum(1 for _feats, label in rows if label)
    base = _impurity(total_pos, total)

    best = None
    best_gain = 1e-12  # only accept a meaningfully positive gain

    for feature in range(feature_count):
        ordered = sorted((feats[feature], 1 if label else 0)
                          for feats, label in rows)
        left_total = 0
        left_pos = 0
        for index in range(total - 1):
            value, label = ordered[index]
            left_total += 1
            left_pos += label
            # Evaluate only at boundaries between distinct feature values.
            if ordered[index + 1][0] == value:
                continue
            right_total = total - left_total
            right_pos = total_pos - left_pos
            weighted = (
                left_total * _impurity(left_pos, left_total)
                + right_total * _impurity(right_pos, right_total)
            ) / total
            gain = base - weighted
            # Strict improvement keeps the first feature / first boundary on
            # ties, which makes fitting and serialization fully deterministic.
            if gain > best_gain:
                best_gain = gain
                best = (feature, value)
    return best


def _grow(rows, depth, feature_count):
    labels = {label for _feats, label in rows}
    if depth >= MAX_DEPTH or len(labels) < 2 or len(rows) < 2 * MIN_LEAF:
        return ("l", _leaf_label(rows))

    split = _best_split(rows, feature_count)
    if split is None:
        return ("l", _leaf_label(rows))

    feature, threshold = split
    left = [row for row in rows if row[0][feature] <= threshold]
    right = [row for row in rows if row[0][feature] > threshold]
    if len(left) < MIN_LEAF or len(right) < MIN_LEAF:
        return ("l", _leaf_label(rows))

    return (
        "n",
        feature,
        threshold,
        _grow(left, depth + 1, feature_count),
        _grow(right, depth + 1, feature_count),
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------


def fit(samples):
    """Fit one shared compact tree from all ``(entity, features, label)`` rows.

    The entity id is accepted for API compatibility but intentionally not used:
    the decision rule is global across routes.  Fitting cost and model size are
    independent of the number of entities.
    """
    rows = []
    for entity, feats, label in samples:
        rows.append((tuple(int(v) for v in feats), 1 if int(label) else 0))

    feature_count = len(rows[0][0]) if rows else 0
    if rows:
        tree = _grow(rows, 0, feature_count)
    else:
        tree = ("l", 0)

    return {"format": FORMAT_VERSION, "feature_count": feature_count, "tree": tree}


def _walk(node, feats):
    while node[0] == "n":
        _tag, feature, threshold, left, right = node
        node = left if feats[feature] <= threshold else right
    return node[1]


def score(model, queries):
    """Return one binary decision per query, in query order."""
    tree = model["tree"]
    out = []
    for _entity, feats in queries:
        values = tuple(int(v) for v in feats)
        out.append(1 if _walk(tree, values) else 0)
    return out


# ---------------------------------------------------------------------------
# Compact canonical serialization
# ---------------------------------------------------------------------------


def _write_node(node, out):
    if node[0] == "l":
        out.append(0)  # leaf tag
        out.append(int(node[1]) & 0xFF)
        return
    _tag, feature, threshold, left, right = node
    out.append(1)  # internal tag
    out.append(int(feature) & 0xFF)
    out.append(int(threshold) & 0xFF)
    _write_node(left, out)
    _write_node(right, out)


def serialize(model):
    """Encode the model as a compact byte string (at most 41 bytes)."""
    out = bytearray()
    out.extend(HEADER)
    out.append(int(model.get("feature_count", 0)) & 0xFF)
    _write_node(model["tree"], out)
    return bytes(out)


def _read_node(data, pos):
    tag = data[pos]
    if tag == 0:
        return ("l", data[pos + 1]), pos + 2
    if tag != 1:
        raise ValueError("admitfast: bad node tag %r at %d" % (tag, pos))
    feature = data[pos + 1]
    threshold = data[pos + 2]
    left, pos = _read_node(data, pos + 3)
    right, pos = _read_node(data, pos)
    return ("n", feature, threshold, left, right), pos


def deserialize(data):
    """Inverse of :func:`serialize`; validates header and full consumption."""
    data = bytes(data)
    if len(data) < len(HEADER) + 1 or not data.startswith(HEADER):
        raise ValueError("admitfast: bad header")
    feature_count = data[len(HEADER)]
    tree, pos = _read_node(data, len(HEADER) + 1)
    if pos != len(data):
        raise ValueError("admitfast: trailing bytes after tree")
    return {"format": FORMAT_VERSION, "feature_count": feature_count, "tree": tree}
