import numpy as np

# Dữ liệu
X = np.array([
    [8, 7, 120],
    [7, 6, 110],
    [9, 8, 130],
    [10, 9, 150],
    [11, 10, 160],
    [10, 8, 155],
    [6, 7, 100],
    [5, 6, 90],
    [6, 5, 95]
])

y = ['A','A','A','B','B','B','C','C','C']

# Điểm cần dự đoán
x_test = np.array([7, 7, 115])

# Tính khoảng cách Euclid
distances = np.sqrt(np.sum((X - x_test)**2, axis=1))

# Lấy k=3 điểm gần nhất
k = 3
nearest_idx = distances.argsort()[:k]

nearest_labels = [y[i] for i in nearest_idx]

# Lấy nhãn xuất hiện nhiều nhất
pred = max(set(nearest_labels), key = nearest_labels.count)

print("Dự đoán mẫu 10:", pred)
