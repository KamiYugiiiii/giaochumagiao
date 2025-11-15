x = [30, 32.4138, 34.8276, 37.2414, 39.6552, 42.069, 44.4828, 46.8966, 49.3103, 51.7241]
y = [448.524, 509.248, 535.104, 551.432, 623.418, 625.992, 655.248, 701.377, 748.918, 757.881]

n = len(x)
a, b = 0, 0  # Khởi tạo tham số
alpha = 0.0001  # Tốc độ học
iterations = 10000  # Số vòng lặp

for _ in range(iterations):
    da = -2/n * sum(xi * (yi - (a*xi + b)) for xi, yi in zip(x, y))
    db = -2/n * sum(yi - (a*xi + b) for xi, yi in zip(x, y))
    a = a - alpha * da
    b = b - alpha * db

print(f"Hệ số hồi quy sau Gradient Descent: a = {a:.4f}, b = {b:.4f}")

x_test = 50
y_pred = a * x_test + b
print(f"Giá dự đoán nhà diện tích {x_test}m^2 là: {y_pred:.3f}")