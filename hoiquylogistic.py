import numpy as np
from sklearn.linear_model import LogisticRegression

# Dữ liệu như trên
X = np.array([
    [10, 1],
    [5, 2],
    [6, 1.8],
    [7, 1],
    [8, 2],
    [9, 0.5],
    [4, 3],
    [5, 2.5],
    [8, 1],
    [4, 2.5],
    [8, 0.1],
    [7, 0.15],
    [4, 1],
    [5, 0.8],
    [7, 0.3],
    [4, 1],
    [5, 0.5],
    [6, 0.3],
    [7, 0.2],
    [8, 0.15]
])

y = np.array([1,1,1,1,1,1,1,1,1,1,0,0,0,0,0,0,0,0,0,0])

# Tạo mô hình và huấn luyện
model = LogisticRegression()
model.fit(X, y)

# In các hệ số theta (coef_ và intercept_)
print("Coef: ", model.coef_)
print("Intercept: ", model.intercept_)

# Dự đoán xác suất
x_test = np.array([[9, 2.5]])
prob = model.predict_proba(x_test)[0,1]
print(f"Xác suất cho điểm {x_test[0]} là: {prob:.4f}")

# Dự đoán nhãn với ngưỡng 0.5 và 0.8
def predict_class(prob, threshold):
    return 1 if prob >= threshold else 0

for t in [0.5, 0.8]:
    y_pred = predict_class(prob, t)
    print(f"Với ngưỡng {t}, nhãn dự đoán là: {y_pred}")