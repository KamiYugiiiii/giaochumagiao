import math
import random

# Hàm sigmoid
def sigmoid(z):
    return 1 / (1 + math.exp(-z))


# Hàm dự đoán cho 1 mẫu
def predict_single(x, weights, bias):
    z = sum([x[i] * weights[i] for i in range(len(weights))]) + bias
    return sigmoid(z)


# Huấn luyện Logistic Regression
def train_logistic_regression(X, y, lr=0.01, epochs=1000):
    n_samples = len(X)
    n_features = len(X[0])

    # Khởi tạo trọng số ngẫu nhiên
    weights = [random.uniform(-1, 1) for _ in range(n_features)]
    bias = 0.0

    # Gradient Descent
    for epoch in range(epochs):
        for i in range(n_samples):
            y_pred = predict_single(X[i], weights, bias)
           # Gradient
            error = y_pred - y[i]

            # Cập nhật trọng số
            for j in range(n_features):
                weights[j] -= lr * error * X[i][j]

            # Cập nhật bias
            bias -= lr * error

        if epoch % 100 == 0:
            print(f"Epoch {epoch}: loss = {error ** 2:.5f}")

    return weights, bias


# Hàm dự đoán nhãn 0/1
def predict(X, weights, bias):
    preds = []
    for x in X:
        p = predict_single(x, weights, bias)
        preds.append(1 if p >= 0.5 else 0)
    return preds


# =======================
# Ví dụ chạy thử
# =======================

# Dữ liệu mẫu (giả sử 2 features)
X = [
    [1, 2],
    [2, 1],
    [2, 3],
    [3, 5],
    [5, 2],
    [6, 1]
]

y = [0, 0, 0, 1, 1, 1]  # Nhãn nhị phân

# Train
weights, bias = train_logistic_regression(X, y, lr=0.01, epochs=2000)

print("\nTrọng số học được:", weights)
print("Bias:", bias)

# Dự đoán cho mẫu mới
test = [[4, 4]]
pred = predict(test, weights, bias)
print("\nDự đoán cho [4,4] =", pred[0])
