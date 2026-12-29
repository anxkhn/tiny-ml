from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split


def split():
    x, y = load_digits(return_X_y=True)
    return train_test_split(x / 16, y, test_size=.2, stratify=y, random_state=42)
