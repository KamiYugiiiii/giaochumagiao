# Dữ liệu
x = [30, 32.4138, 34.8276, 37.2414, 39.6552, 42.069, 44.4828, 46.8966, 49.3103, 51.7241]
y = [448.524, 509.248, 535.104, 551.432, 623.418, 625.992, 655.248, 701.377, 748.918, 757.881]
n = len(x)
sum_x = sum(x)
sum_y = sum(y)
sum_x2 = sum(xi**2 for xi in x)
sum_xy = sum(xi * yi for xi, yi in zip(x, y))
a = (n * sum_xy - sum_x * sum_y) / (n * sum_x2 - sum_x**2)
b = (sum_y / n) - a * (sum_x / n)
print(f"Hệ số hồi quy: a = {a:.4f}, b = {b:.4f}")
x_test = 50
y_pred = a * x_test + b
print(f"Giá dự đoán nhà diện tích {x_test}m^2 là: {y_pred:.3f}")