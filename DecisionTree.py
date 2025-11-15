import numpy as np
from collections import Counter

# Hàm tính entropy
def entropy(y):
    total = len(y)
    counts = Counter(y)
    ent = 0.0
    for count in counts.values():
        p = count / total
        ent -= p * np.log2(p) if p > 0 else 0
    return ent

# Hàm chia dữ liệu
def split_data(X, y, feature_index):
    subsets = {}
    for xi, yi in zip(X, y):
        key = xi[feature_index]
        if key not in subsets:
            subsets[key] = {'X': [], 'y': []}
        subsets[key]['X'].append(xi)
        subsets[key]['y'].append(yi)
    return subsets

# Tính thông tin thu được
def info_gain(X, y, feature_index):
    base_entropy = entropy(y)
    subsets = split_data(X, y, feature_index)
    total = len(y)
    new_entropy = 0.0
    for subset in subsets.values():
        p = len(subset['y']) / total
        new_entropy += p * entropy(subset['y'])
    return base_entropy - new_entropy

# Xây dựng cây đệ quy
def build_tree(X, y, features):
    if len(set(y)) == 1:
        return y[0]
    if not features or len(X) == 0:
        return Counter(y).most_common(1)[0][0]
    gains = [(feat, info_gain(X, y, feat)) for feat in features]
    best_feature, best_gain = max(gains, key=lambda x: x[1])
    if best_gain == 0:
        return Counter(y).most_common(1)[0][0]
    tree = {best_feature:{}}
    subsets = split_data(X, y, best_feature)
    remaining_features = [f for f in features if f != best_feature]
    for feature_value, subset in subsets.items():
        subtree = build_tree(subset['X'], subset['y'], remaining_features)
        tree[best_feature][feature_value] = subtree
    return tree

# Hàm in ra luật cây (đệ quy)
def print_rules(tree, feature_names, value_map, indent=''):
    if not isinstance(tree, dict):
        print(f"{indent}=> Loại {tree}")
        return
    feature = next(iter(tree))
    for value, subtree in tree[feature].items():
        # Biến đổi giá trị số zurück thành chuỗi biểu diễn
        value_str = value_map[feature_names[feature]].get(value, str(value))
        print(f"{indent}Nếu {feature_names[feature]} = {value_str}:")
        print_rules(subtree, feature_names, value_map, indent + "  ")

def predict(tree, x):
    if not isinstance(tree, dict):
        return tree
    feature = next(iter(tree))
    feature_value = x[feature]
    subtree = tree[feature].get(feature_value)
    if subtree is None:
        # Trường hợp giá trị không có trong cây -> lấy nhãn phổ biến nhất
        return Counter(y_train).most_common(1)[0][0]
    else:
        return predict(subtree, x)

# Mã hóa dữ liệu (như phần trước)
color_map = {"Xanh":1, "Vàng":2, "Trắng":3}
height_map = {"Thấp":1, "TB":2, "Cao":3}
activity_map = {"Ít":1, "TB":2, "Nhiều":3}
sport_map = {"Chạy bộ":1, "Cầu lông":2}

# Dữ liệu gốc
raw_data = [
    ["Xanh", "Cao", "Nhiều", "Cầu lông", 1],
    ["Vàng", "Thấp", "Ít", "Chạy bộ", 1],
    ["Xanh", "Thấp", "TB", "Chạy bộ", 1],
    ["Trắng", "Thấp", "Ít", "Cầu lông", 2],
    ["Vàng", "Cao", "Ít", "Cầu lông", 2],
    ["Vàng", "Thấp", "TB", "Cầu lông", 2],
    ["Trắng", "Cao", "Nhiều", "Chạy bộ", 2],
    ["Vàng", "TB", "TB", "Chạy bộ", 1],
    ["Xanh", "TB", "Nhiều", "Cầu lông", 1],
    ["Trắng", "Cao", "Ít", "Chạy bộ", None]
]

# Mã hóa dữ liệu
X_encoded = []
y = []
for row in raw_data:
    X_encoded.append([
        color_map[row[0]],
        height_map[row[1]],
        activity_map[row[2]],
        sport_map[row[3]]
    ])
    y.append(row[4])

# Huấn luyện không có mẫu cuối chưa nhãn
X_train = [x for x, yi in zip(X_encoded, y) if yi is not None]
y_train = [yi for yi in y if yi is not None]
features = [0, 1, 2, 3]
feature_names = ['Màu', 'Chiều cao', 'Mức độ hoạt động', 'Môn yêu thích']

# Bảng ánh xạ ngược: số -> chuỗi (để in rõ ràng)
reverse_maps = {
    'Màu': {v:k for k,v in color_map.items()},
    'Chiều cao': {v:k for k,v in height_map.items()},
    'Mức độ hoạt động': {v:k for k,v in activity_map.items()},
    'Môn yêu thích': {v:k for k,v in sport_map.items()}
}

# Xây dựng cây
tree_model = build_tree(X_train, y_train, features)

# In tập luật cây quyết định
print("Tập luật cây quyết định:")
print_rules(tree_model, feature_names, reverse_maps)


x_test = X_encoded[-1]
y_pred_manual = predict(tree_model, x_test)
print(f"Dự đoán loại mẫu 10 bằng cây : {y_pred_manual}")