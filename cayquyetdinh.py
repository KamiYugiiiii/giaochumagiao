import numpy as np
from sklearn.tree import DecisionTreeClassifier
from sklearn import tree

# Dữ liệu mẫu
X = [
    ['Xanh', 'Cao', 'Nhiều', 'Cầu lông'],
    ['Vàng', 'Thấp', 'Ít', 'Chạy bộ'],
    ['Xanh', 'Thấp', 'TB', 'Chạy bộ'],
    ['Trắng', 'Thấp', 'Ít', 'Cầu lông'],
    ['Vàng', 'Cao', 'Ít', 'Cầu lông'],
    ['Vàng', 'Thấp', 'TB', 'Cầu lông'],
    ['Trắng', 'Cao', 'Nhiều', 'Chạy bộ'],
    ['Vàng', 'TB', 'TB', 'Chạy bộ'],
    ['Xanh', 'TB', 'Nhiều', 'Cầu lông'],
    ['Trắng', 'Cao', 'Ít', 'Chạy bộ']
]

y = [1,1,1,2,2,2,2,1,1,None]  # Mẫu 10 chưa có nhãn

# Mã hóa dữ liệu phân loại sang số
from sklearn.preprocessing import LabelEncoder

le_color = LabelEncoder()
le_height = LabelEncoder()
le_activity = LabelEncoder()
le_sport = LabelEncoder()

color_encoded = le_color.fit_transform([row[0] for row in X])
height_encoded = le_height.fit_transform([row[1] for row in X])
activity_encoded = le_activity.fit_transform([row[2] for row in X])
sport_encoded = le_sport.fit_transform([row[3] for row in X])

# Tạo ma trận đặc trưng

X_encoded = np.array(list(zip(color_encoded, height_encoded, activity_encoded, sport_encoded)))

# Tách dữ liệu huấn luyện (bỏ mẫu 10 chưa có nhãn)
X_train = X_encoded[:-1]
y_train = y[:-1]

# Huấn luyện mô hình cây quyết định
clf = DecisionTreeClassifier(criterion='entropy')  # dùng entropy để xây dựng cây
clf.fit(X_train, y_train)

# Dự đoán mẫu chưa biết
X_test = X_encoded[-1].reshape(1, -1)
y_pred = clf.predict(X_test)

print(f"Dự đoán loại cho mẫu thứ 10 là: {y_pred[0]}")

# In tập luật đơn giản
r = tree.export_text(clf, feature_names=['Màu', 'Chiều cao', 'Mức độ hoạt động', 'Môn yêu thích'])
print("\nTập luật cây quyết định:\n")
print(r)