from src.data_loader import load_bhmsds
import numpy as np


x, y, classes = load_bhmsds()
print(dict(zip(*np.unique(y, return_counts=True))))