import numpy as np

# 1. Dữ liệu đầu vào
X = np.array([
    [13, 12, 9],
    [11, 13, 8],
    [8, 8, 8],
    [8, 9, 9],
    [7, 6, 8],
    [6, 7, 9],
    [7, 6, 4],
    [6, 7, 5],
    [2, 1, 2],
    [3, 2, 3]
])

# 2. Mã hóa nhãn thành số
label_map = {'A': 0, 'B': 1, 'C': 2, 'D': 3, 'E': 4}
y_labels = ['A', 'A', 'B', 'B', 'C', 'C', 'D', 'D', 'E', 'E']
y = np.array([label_map[label] for label in y_labels])

# 3. Thêm bias (cột 1) cho X
X_b = np.hstack((np.ones((X.shape[0], 1)), X))

# 4. Khởi tạo trọng số cho 5 perceptron (5 lớp)
num_classes = 5
num_features = X_b.shape[1]
weights = np.zeros((num_classes, num_features))


# 5. Hàm activation (bậc thang)
def step(x):
    return 1 if x >= 0 else 0


# 6. One-vs-rest vector nhãn: với mỗi lớp tạo nhãn 1 nếu thuộc lớp đó, 0 nếu không
def one_vs_rest_labels(y, class_idx):
    return np.array([1 if label == class_idx else 0 for label in y])


# 7. Huấn luyện model perceptron đa lớp
def train_perceptron(X, y, num_classes, epochs=20, lr=0.01):
    weights = np.zeros((num_classes, X.shape[1]))

    for epoch in range(epochs):
        errors = 0
        for i, x_i in enumerate(X):
            for c in range(num_classes):
                target = 1 if y[i] == c else 0
                activation = np.dot(weights[c], x_i)
                pred = step(activation)
                update = lr * (target - pred)
                if update != 0:
                    weights[c] += update * x_i
                    errors += 1
        if errors == 0:
            print(f"Converged at epoch {epoch}")
            break
    return weights


weights = train_perceptron(X_b, y, num_classes, epochs=100, lr=0.1)


# 8. Hàm dự đoán lớp cho dữ liệu mới
def predict(X, weights):
    X_b = np.hstack((np.ones((X.shape[0], 1)), X))
    activations = np.dot(weights, X_b.T)  # shape: (num_classes, num_samples)
    pred_classes = np.argmax(activations, axis=0)
    return pred_classes


# 9. Dự đoán cho dữ liệu train
y_pred = predict(X, weights)

# print("Kết quả dự đoán trên train:")
# for i, pred in enumerate(y_pred):
#     class_label = [k for k, v in label_map.items() if v == pred][0]
#     print(f"Mẫu {i + 1}: dự đoán nhãn = {class_label}, thực tế = {y_labels[i]}")

# 10. Dự đoán mẫu mới (11)
x_new = np.array([[3, 3, 5]])  # chưa biết nhãn
pred_new = predict(x_new, weights)[0]
class_new = [k for k, v in label_map.items() if v == pred_new][0]

print("\nDự đoán mẫu mới [3, 3, 5]: Loại", class_new)
