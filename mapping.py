"""How several text columns become one text. Mirrors validator/data.py, which the full product uses."""


def combine(row, columns, joiner=" | "):
    """Join the non-empty values of the chosen columns, in the order given."""
    return joiner.join(v for v in ((row.get(c) or "").strip() for c in columns) if v)
