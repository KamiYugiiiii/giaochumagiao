import numpy as np
from sklearn.neighbors import KNeighborsClassifier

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

y = np.array(['A','A','A','B','B','B','C','C','C'])

# Mẫu cần dự đoán
x_test = np.array([[7, 7, 115]])

# KNN
knn = KNeighborsClassifier(n_neighbors=3)
knn.fit(X, y)

pred = knn.predict(x_test)
print("Dự đoán mẫu 10:", pred[0])
