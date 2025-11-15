from sklearn.linear_model import LinearRegression
import numpy as np

x = np.array([30, 32.4138, 34.8276, 37.2414, 39.6552, 42.069, 44.4828, 46.8966, 49.3103, 51.7241]).reshape(-1, 1)
y = np.array([448.524, 509.248, 535.104, 551.432, 623.418, 625.992, 655.248, 701.377, 748.918, 757.881])

model = LinearRegression()
model.fit(x, y)

a = model.coef_[0]
b = model.intercept_

print(f"Hệ số hồi quy sklearn: a = {a:.4f}, b = {b:.4f}")

x_test = np.array([[50]])
y_pred = model.predict(x_test)
print(f"Giá dự đoán nhà diện tích {x_test[0][0]}m^2 là: {y_pred[0]:.3f}")