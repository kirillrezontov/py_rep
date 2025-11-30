from sklearn import datasets, linear_model, model_selection, neighbors
from sklearn.metrics import classification_report
import numpy as np
import matplotlib.image as mpimg
from sklearn.neural_network import MLPClassifier

ds=datasets.load_digits()
x=ds.data
y=ds.target
X_train, X_test, y_train, y_test = model_selection.train_test_split(x, y, test_size=0.3)
clf = linear_model.LogisticRegression(random_state=0, max_iter=2000)
model = clf.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_train_pred = model.predict(X_train)
print(model.score(X_test, y_test))
print(classification_report(y_test, y_pred))
knc=neighbors.KNeighborsClassifier(
   n_neighbors=4,
   weights='distance',
   metric='euclidean',
)
knc.fit(X_train, y_train)
predicted = knc.predict(X_test)
Y_train_pred = knc.predict(X_train)

print('Доля верных на обучающей:', np.mean(Y_train_pred.ravel() == y_train.ravel()) * 100)
print('Доля верных на тестовой:', np.mean(predicted.ravel() == y_test.ravel()) * 100)

print('Метрики:\n', classification_report(y_test, predicted))

from sklearn.ensemble import RandomForestClassifier
rfc = RandomForestClassifier()
rfc.fit(X_train, y_train)
score = rfc.score(X_test, y_test)
fpredicted = rfc.predict(X_test)
Yf_train_pred = rfc.predict(X_train)

print('Доля верных на обучающей:', np.mean(Yf_train_pred.ravel() == y_train.ravel()) * 100)
print('Доля верных на тестовой:', np.mean(fpredicted.ravel() == y_test.ravel()) * 100)

print('Метрики:\n', classification_report(y_test, predicted))

mlp = MLPClassifier(hidden_layer_sizes=(10, 10, 10), max_iter=1000)
mlp.fit(X_train, y_train)
Npredictions = mlp.predict(X_test)
print("NN:\n", classification_report(y_test,Npredictions))

img=mpimg.imread("all.png")[:,:,:3]

for i in range(0,img.shape[1],8):
    aimg = (16-img[:,i:i+8].mean(axis=2)*16).astype(np.int8)
    aimg=aimg.reshape(1,-1)
    print(clf.predict(aimg)[0])
    print(knc.predict(aimg)[0])
    print(rfc.predict(aimg)[0])
    print(mlp.predict(aimg)[0])