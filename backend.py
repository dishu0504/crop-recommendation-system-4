"""Crop recommender: data loading, training aur prediction."""
from pathlib import Path
import pandas as pd
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, recall_score, confusion_matrix

FEATURES = ['nitrogen', 'phosphorus', 'potassium', 'temperature_c', 'rainfall_mm', 'soil_ph']
DATA = Path(__file__).parent / 'crop_data.csv'


def knn(k):
    return make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=k))


def train():
    df = pd.read_csv(DATA).dropna()
    X, y = df[FEATURES], df['crop']
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)

    best_k = max(range(1, 16),
                 key=lambda k: cross_val_score(knn(k), X_train, y_train, cv=5).mean())
    models = {
        'k-NN': knn(best_k).fit(X_train, y_train),
        'Decision Tree': DecisionTreeClassifier(max_depth=3, random_state=42).fit(X_train, y_train),
    }

    labels = sorted(y.unique())
    metrics = {}
    for name, model in models.items():
        pred = model.predict(X_test)
        metrics[name] = {
            'accuracy': accuracy_score(y_test, pred),
            'confusion': pd.DataFrame(confusion_matrix(y_test, pred, labels=labels),
                                      index=labels, columns=labels),
            'recall': dict(zip(labels, recall_score(y_test, pred, labels=labels, average=None))),
        }
    return {'models': models, 'metrics': metrics, 'k': best_k, 'X': X_train, 'y': y_train}


def recommend(bundle, values):
    """values: {feature: number}. Return (crop, matching count, similar fields)."""
    row = pd.DataFrame([values])[FEATURES]
    scaler, neighbours = bundle['models']['k-NN']
    crop = bundle['models']['k-NN'].predict(row)[0]
    _, idx = neighbours.kneighbors(scaler.transform(row))
    near = bundle['X'].iloc[idx[0]].assign(crop=bundle['y'].iloc[idx[0]].values)
    return crop, int((near['crop'] == crop).sum()), near
