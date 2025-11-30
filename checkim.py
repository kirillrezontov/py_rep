import numpy as np
import matplotlib.image as mpimg
from matplotlib import pyplot as plt
from sklearn.model_selection import cross_val_score
from sklearn.datasets import load_digits
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from PIL import Image
# Модели
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.neural_network import MLPClassifier

# Загружаем данные
X, y = load_digits(return_X_y=True)

# Список моделей
models = {
    "LogisticRegression": make_pipeline(
        StandardScaler(), LogisticRegression(max_iter=2000)
    ),
    "KNN": make_pipeline(
        StandardScaler(), KNeighborsClassifier()
    ),
    "SVC": make_pipeline(
        StandardScaler(), SVC()
    ),
    "RandomForest": RandomForestClassifier(random_state=42),
    # Раскомментированная модель
    "GradientBoosting": GradientBoostingClassifier(random_state=42),
    "MLP": make_pipeline(
        StandardScaler(), MLPClassifier(hidden_layer_sizes=(64, 32), max_iter=1500, random_state=42)
    )
}

print("Тестирование моделей с кросс-валидацией (cv=5)...\n")

results = {}

# Прогоняем все модели
for name, model in models.items():
    # Используем n_jobs=-1 для ускорения, если модель поддерживает (RandomForest, GradientBoosting)
    n_jobs = -1 if name in ["RandomForest", "GradientBoosting"] else None
    scores = cross_val_score(model, X, y, cv=5, n_jobs=n_jobs)
    results[name] = (np.mean(scores), np.std(scores))
    print(f"✅ {name:20}  mean={np.mean(scores):.4f}   std={np.std(scores):.4f}")

# Определяем лучшую модель
best_model_name = max(results, key=lambda k: results[k][0])

print("\n" + "=" * 50)
print(f"🏆 Лучшая модель по средней точности: {best_model_name}")
print(f"Её accuracy: {results[best_model_name][0]:.4f}")
print("=" * 50)

# Обучаем все модели на полном наборе данных для предсказания
print("\nОбучение всех моделей на полном наборе данных...")
for name, model in models.items():
    model.fit(X, y)
print("Обучение завершено.")

# --- Тестирование на внешнем изображении ---
print("\n" + "#" * 50)
print("🔍 Предсказания на фрагментах изображения 'all.png'")
print("#" * 50)

try:
    # Загружаем изображение
    img = np.array(Image.open("all_2.png").resize((40, 8), Image.Resampling.LANCZOS).convert('L'))
    # Проверяем и обрабатываем каждый фрагмент 8x8
    for i in range(0, img.shape[1], 8):
        # Вырезаем фрагмент 8x8. mean(axis=2) усредняет RGB каналы
        aimg = img[:, i:i + 8]
        # Преобразование в формат данных load_digits (пиксели 0-16, 64 признака)
        # 1. Усредняем RGB (получаем один канал)
        # 2. Инвертируем и масштабируем. Считаем, что белый фон (1.0) должен стать 0, а черный (0.0) стать 16.
        #    Исходные данные mpimg.imread обычно в [0.0, 1.0], load_digits в [0, 16].
        #    Формула (16 - value * 16) инвертирует шкалу.
        aimg_scaled = (16-(aimg/255.0)*16).astype(np.int8)
        plt.imshow(aimg_scaled, cmap='gray')
        plt.show()
        # Переводим в вектор 1x64, как ожидают модели
        aimg_vector = aimg_scaled.reshape(1, -1)

        print(f"\nЦифра #{i // 8 + 1} (столбец {i + 1}-{i + 8}):")

        # Прогоняем через все обученные модели
        for name, model in models.items():
            prediction = model.predict(aimg_vector)[0]
            print(f"{name:20}: {prediction}")

except FileNotFoundError:
    print("\n🚨 Ошибка: Файл 'all.png' не найден. Пропустили этап предсказания на внешнем изображении.")
except IndexError:
    print("\n🚨 Ошибка: Проверьте размеры файла 'all.png'. Он должен содержать строки цифр, каждая 8 пикселей в высоту.")
except Exception as e:
    print(f"\n🚨 Непредвиденная ошибка при обработке 'all.png': {e}")