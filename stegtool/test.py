from dataset import load_dataset
X, y = load_dataset("data/cover", "data/stego")
print(X.shape, y.shape)
