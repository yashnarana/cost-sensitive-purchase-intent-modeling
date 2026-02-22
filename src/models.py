from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import pandas as pd

from sklearn.decomposition import PCA
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier

@dataclass
class ModelBundle:
    name: str
    model: object

def build_knn(n_neighbors: int = 45, use_pca: bool = True) -> ModelBundle:
    """
    KNN with optional PCA on numeric features. Since our X already includes one-hot,
    PCA across all columns can be okay but sometimes hurts interpretability.
    This pipeline standardizes then PCA then KNN.
    """
    if use_pca:
        pipe = Pipeline([
            ("scaler", StandardScaler(with_mean=False)),  # safer for sparse-ish one-hot
            ("pca", PCA(n_components=0.95, random_state=42)),
            ("knn", KNeighborsClassifier(n_neighbors=n_neighbors, metric="euclidean")),
        ])
        return ModelBundle("knn_pca", pipe)

    knn = KNeighborsClassifier(n_neighbors=n_neighbors, metric="euclidean")
    return ModelBundle("knn", knn)

def build_random_forest(
    n_estimators: int = 600,
    max_depth: Optional[int] = 10,
    max_features=0.5,
    random_state: int = 12345
) -> ModelBundle:
    rf = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        max_features=max_features,
        n_jobs=-1,
        random_state=random_state
    )
    return ModelBundle("random_forest", rf)

def build_decision_tree(max_depth: int = 4, random_state: int = 12345) -> ModelBundle:
    dt = DecisionTreeClassifier(max_depth=max_depth, random_state=random_state)
    return ModelBundle("decision_tree", dt)