import pandas as pd
import tensorflow as tf 

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from keras.models import Sequential
from keras.layers import Dense, Input

df = pd.read_csv('faults.csv')

X = df.iloc[:, :-7]
y = df.iloc[:, -7:]

X_train, X_temp, y_train, y_temp = train_test_split(
    X, y, 
    test_size=0.2, 
    random_state=42
    )

X_val, X_test, y_val, y_test = train_test_split(
    X_temp, y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
    )

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

tf.keras.utils.set_random_seed(42)

model1 = Sequential([
    Input(shape=(27,)),
    Dense(32, activation="relu"),
    Dense(7, activation="softmax")
])

model2 = Sequential([
    Input(shape=(27,)),
    Dense(64, activation="relu"),
    Dense(32, activation="relu"),
    Dense(7, activation="softmax")
])

model3 = Sequential([
    Input(shape=(27,)),
    Dense(64, activation="tanh"),
    Dense(32, activation="tanh"),
    Dense(16, activation="tanh"),
    Dense(7, activation="softmax")
])

models = [model1, model2, model3]

for model in models:
    model.compile(
        optimizer="adam",
        loss="categorical_crossentropy",
        metrics=["accuracy"]
    )

results = []

for i, model in enumerate(models, start=1):

    print(f"\nTraining Model {i}")

    model.fit(
        X_train_scaled,
        y_train,
        validation_data=(X_val_scaled, y_val),
        epochs=100,
        batch_size=32,
        verbose=0
    )

    train_loss, train_acc = model.evaluate(
        X_train_scaled, y_train, verbose=0
    )

    val_loss, val_acc = model.evaluate(
        X_val_scaled, y_val, verbose=0
    )

    test_loss, test_acc = model.evaluate(
        X_test_scaled, y_test, verbose=0
    )

    results.append({
        "Model": f"Model {i}",
        "Training Accuracy": round(train_acc * 100, 2),
        "Validation Accuracy": round(val_acc * 100, 2),
        "Test Accuracy": round(test_acc * 100, 2)
    })
    
results_df = pd.DataFrame(results)

results_df["Architecture"] = [
    "27-32-7 (ReLU)",
    "27-64-32-7 (ReLU)",
    "27-64-32-16-7 (Tanh)"
]

results_df = results_df[
    [
        "Model",
        "Architecture",
        "Training Accuracy",
        "Validation Accuracy",
        "Test Accuracy"
    ]
]

print("\nFinal Results:")
print(results_df.to_string(index=False))

results_df.to_csv("results.csv", index=False)