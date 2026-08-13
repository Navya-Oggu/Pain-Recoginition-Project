import numpy as np

X_train = np.load('X_train.npy')
y_train = np.load('y_train.npy')
X_test = np.load('X_test.npy')
y_test = np.load('y_test.npy')

def sigmoid(z):
    return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

def train_logistic(X, y, epochs=2000, lr=0.1):
    w = np.zeros(X.shape[1])
    for i in range(epochs):
        z = np.dot(X, w)
        y_pred = sigmoid(z)
        gradient = np.dot(X.T, (y_pred - y)) / len(y)
        w -= lr * gradient
    return w

print("Training logistic regression...")
weights = train_logistic(X_train, y_train)

# Test accuracy
y_pred = sigmoid(np.dot(X_test, weights)) > 0.5
accuracy = np.mean(y_pred == y_test)
print(f"🎯 ACCURACY: {accuracy:.3f} ({accuracy*100:.1f}%)")

np.save('model_weights.npy', weights)
print("✅ Model saved!")

