import numpy as np
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import Perceptron

# Dataset
X = np.array([
    [13,12,9],
    [11,13,8],
    [8,8,8],
    [8,9,9],
    [7,6,8],
    [6,7,9],
    [7,6,4],
    [6,7,5],
    [2,1,2],
    [3,3,5]
])

y = np.array(["A","A","B","B","C","C","D","E","E", "?"])

# Train only on known labels
mask = y != "?"
X_train = X[mask]
y_train = y[mask]

le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)

clf = Perceptron(max_iter=1000, eta0=0.1)
clf.fit(X_train, y_train_enc)

# Predict for the test sample (row 10)
test_sample = X[-1].reshape(1,-1)
pred = clf.predict(test_sample)
pred_label = le.inverse_transform(pred)

print("ket qua du doan 10:", pred_label[0])