import numpy as np
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import confusion_matrix, accuracy_score

from scipy.optimize import linear_sum_assignment


import sys, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

# ==========================================
# 1. Генерация исходных данных
# ==========================================

np.random.seed(2)

# Центры трех нормальных распределений
centers = [
    (3, 3),
    (9, 2),
    (9, 6)
]

# Диагональные ковариационные матрицы
covariances = [
    np.diag([1.5, 1.5]),
    np.diag([1, 1]),
    np.diag([1, 1])
]

# Генерируем по 200 точек для каждого класса
X1 = np.random.multivariate_normal(centers[0], covariances[0], 200)
X2 = np.random.multivariate_normal(centers[1], covariances[1], 200)
X3 = np.random.multivariate_normal(centers[2], covariances[2], 200)

# Объединяем выборки
X = np.vstack((X1, X2, X3))

# Создаем метки классов
y = np.array([0] * 200 + [1] * 200 + [2] * 200)

print("Размер исходной выборки:", X.shape)


# ==========================================
# 2. Визуализация исходных данных
# ==========================================

plt.figure(figsize=(8, 6))

plt.scatter(X1[:, 0], X1[:, 1], label="Класс 1")
plt.scatter(X2[:, 0], X2[:, 1], label="Класс 2")
plt.scatter(X3[:, 0], X3[:, 1], label="Класс 3")

plt.title("Исходные данные")
plt.xlabel("Признак X1")
plt.ylabel("Признак X2")
plt.legend()
plt.grid()
plt.show()


# ==========================================
# 3. Кластеризация методом K-means
# ==========================================

kmeans = KMeans(
    n_clusters=3,
    random_state=2,
    n_init=10
)

clusters = kmeans.fit_predict(X)

# Матрица соответствия кластеров исходным классам
cm = confusion_matrix(y, clusters)

# Сопоставляем номера кластеров с исходными классами
row_ind, col_ind = linear_sum_assignment(-cm)

mapping = {
    cluster: original_class
    for original_class, cluster in zip(row_ind, col_ind)
}

# Преобразуем номера кластеров в номера классов
clusters_mapped = np.array([mapping[c] for c in clusters])

# Определяем ошибочно распределенные точки
kmeans_errors = clusters_mapped != y

print("\n========== K-MEANS ==========")
print("Количество ошибок:", np.sum(kmeans_errors))
print("Доля ошибок:", round(np.mean(kmeans_errors) * 100, 2), "%")

# График кластеризации
plt.figure(figsize=(8, 6))

plt.scatter(
    X[clusters_mapped == 0, 0],
    X[clusters_mapped == 0, 1],
    label="Кластер 1"
)

plt.scatter(
    X[clusters_mapped == 1, 0],
    X[clusters_mapped == 1, 1],
    label="Кластер 2"
)

plt.scatter(
    X[clusters_mapped == 2, 0],
    X[clusters_mapped == 2, 1],
    label="Кластер 3"
)

# Выделяем ошибочные точки
plt.scatter(
    X[kmeans_errors, 0],
    X[kmeans_errors, 1],
    color="red",
    marker="x",
    s=100,
    label="Ошибки"
)

plt.title("Кластеризация методом K-means")
plt.xlabel("Признак X1")
plt.ylabel("Признак X2")
plt.legend()
plt.grid()
plt.show()


# ==========================================
# 4. Разделение на обучающую и тестовую выборки
# ==========================================

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=2,
    stratify=y
)

print("\nРазмер обучающей выборки:", len(X_train))
print("Размер тестовой выборки:", len(X_test))


# ==========================================
# 5. Классификация методом K ближайших соседей
# ==========================================
# ==========================================
# 5. Классификация методом K ближайших соседей
# ==========================================

knn = KNeighborsClassifier(n_neighbors=5)

knn.fit(X_train, y_train)

# Предсказания на обучающей выборке
y_pred_knn_train = knn.predict(X_train)
knn_train_errors = y_pred_knn_train != y_train

# Предсказания на тестовой выборке
y_pred_knn = knn.predict(X_test)
knn_errors = y_pred_knn != y_test

print("\n========== KNN ==========")

print("Обучающая выборка:")
print("Количество ошибок:", np.sum(knn_train_errors))
print("Доля ошибок:", round(np.mean(knn_train_errors) * 100, 2), "%")

print("\nТестовая выборка:")
print("Количество ошибок:", np.sum(knn_errors))
print("Доля ошибок:", round(np.mean(knn_errors) * 100, 2), "%")

print("\nМатрица ошибок на обучающей выборке:")
print(confusion_matrix(y_train, y_pred_knn_train))

print("\nМатрица ошибок на тестовой выборке:")
print(confusion_matrix(y_test, y_pred_knn))


# График результатов KNN на обучающей выборке
plt.figure(figsize=(8, 6))

plt.scatter(
    X_train[:, 0],
    X_train[:, 1],
    c=y_pred_knn_train,
    cmap="viridis",
    label="Предсказанные классы"
)

plt.scatter(
    X_train[knn_train_errors, 0],
    X_train[knn_train_errors, 1],
    color="red",
    marker="x",
    s=100,
    label="Ошибки"
)

plt.title("KNN: обучающая выборка")
plt.xlabel("Признак X1")
plt.ylabel("Признак X2")
plt.legend()
plt.grid()
plt.show()


# График результатов KNN на тестовой выборке
plt.figure(figsize=(8, 6))

plt.scatter(
    X_test[:, 0],
    X_test[:, 1],
    c=y_pred_knn,
    cmap="viridis",
    label="Предсказанные классы"
)

plt.scatter(
    X_test[knn_errors, 0],
    X_test[knn_errors, 1],
    color="red",
    marker="x",
    s=100,
    label="Ошибки"
)

plt.title("KNN: тестовая выборка")
plt.xlabel("Признак X1")
plt.ylabel("Признак X2")
plt.legend()
plt.grid()
plt.show()

# ==========================================
# 6. Классификация наивным байесовским методом
# ==========================================
bayes = GaussianNB()

bayes.fit(X_train, y_train)

# Предсказания на обучающей выборке
y_pred_bayes_train = bayes.predict(X_train)
bayes_train_errors = y_pred_bayes_train != y_train

# Предсказания на тестовой выборке
y_pred_bayes = bayes.predict(X_test)
bayes_errors = y_pred_bayes != y_test

print("\n========== NAIVE BAYES ==========")

print("Обучающая выборка:")
print("Количество ошибок:", np.sum(bayes_train_errors))
print("Доля ошибок:", round(np.mean(bayes_train_errors) * 100, 2), "%")

print("\nТестовая выборка:")
print("Количество ошибок:", np.sum(bayes_errors))
print("Доля ошибок:", round(np.mean(bayes_errors) * 100, 2), "%")

print("\nМатрица ошибок на обучающей выборке:")
print(confusion_matrix(y_train, y_pred_bayes_train))

print("\nМатрица ошибок на тестовой выборке:")
print(confusion_matrix(y_test, y_pred_bayes))


# График результатов Naive Bayes на обучающей выборке
plt.figure(figsize=(8, 6))

plt.scatter(
    X_train[:, 0],
    X_train[:, 1],
    c=y_pred_bayes_train,
    cmap="viridis",
    label="Предсказанные классы"
)

plt.scatter(
    X_train[bayes_train_errors, 0],
    X_train[bayes_train_errors, 1],
    color="red",
    marker="x",
    s=100,
    label="Ошибки"
)

plt.title("Naive Bayes: обучающая выборка")
plt.xlabel("Признак X1")
plt.ylabel("Признак X2")
plt.legend()
plt.grid()
plt.show()


# График результатов Naive Bayes на тестовой выборке
plt.figure(figsize=(8, 6))

plt.scatter(
    X_test[:, 0],
    X_test[:, 1],
    c=y_pred_bayes,
    cmap="viridis",
    label="Предсказанные классы"
)

plt.scatter(
    X_test[bayes_errors, 0],
    X_test[bayes_errors, 1],
    color="red",
    marker="x",
    s=100,
    label="Ошибки"
)

plt.title("Naive Bayes: тестовая выборка")
plt.xlabel("Признак X1")
plt.ylabel("Признак X2")
plt.legend()
plt.grid()
plt.show()

# ==========================================
# 7. Сравнение результатов
# ==========================================

print("\n========== СРАВНЕНИЕ МЕТОДОВ ==========")

print("\nКоличество ошибок:")

print(f"K-means (вся выборка): "
      f"{np.sum(kmeans_errors)} из {len(X)}")

print(f"KNN (обучающая выборка): "
      f"{np.sum(knn_train_errors)} из {len(X_train)}")

print(f"KNN (тестовая выборка): "
      f"{np.sum(knn_errors)} из {len(X_test)}")

print(f"Naive Bayes (обучающая выборка): "
      f"{np.sum(bayes_train_errors)} из {len(X_train)}")

print(f"Naive Bayes (тестовая выборка): "
      f"{np.sum(bayes_errors)} из {len(X_test)}")


print("\nТочность классификации:")

print(f"K-means: "
      f"{accuracy_score(y, clusters_mapped) * 100:.2f}%")

print(f"KNN (обучающая выборка): "
      f"{accuracy_score(y_train, y_pred_knn_train) * 100:.2f}%")

print(f"KNN (тестовая выборка): "
      f"{accuracy_score(y_test, y_pred_knn) * 100:.2f}%")

print(f"Naive Bayes (обучающая выборка): "
      f"{accuracy_score(y_train, y_pred_bayes_train) * 100:.2f}%")

print(f"Naive Bayes (тестовая выборка): "
      f"{accuracy_score(y_test, y_pred_bayes) * 100:.2f}%")

#на обучщающей выборке тоже классифицировать точки надо и строить график по ним 
# сравнить количество ошибок на обучающей выборке       