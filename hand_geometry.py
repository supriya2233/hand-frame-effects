def distance(a, b):
    return ((a.x - b.x) ** 2 + (a.y - b.y) ** 2) ** 0.5


def hand_anchor(landmark):
    """Return the index tip, thumb tip, and a scale for one hand."""
    span = distance(landmark[5], landmark[0]) + 1e-6
    return landmark[8], landmark[4], span
