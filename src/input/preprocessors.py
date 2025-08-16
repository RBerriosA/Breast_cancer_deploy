import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

class AgeTransformer(BaseEstimator, TransformerMixin):
    """Transformador personalizado para convertir edad de días a años"""
    
    def __init__(self):
        pass
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_transformed = X.copy()
        X_transformed['age'] = X_transformed['age'] / 365
        return X_transformed


class FeatureDropper(BaseEstimator, TransformerMixin):
    """Transformador para eliminar ID y otras columnas no necesarias"""
    
    def __init__(self, features_to_drop=['id']):
        self.features_to_drop = features_to_drop
    
    def fit(self, X, y=None):
        return self
    
    def transform(self, X):
        X_transformed = X.copy()
        # Eliminar columnas que existan en el dataset
        cols_to_drop = [col for col in self.features_to_drop if col in X_transformed.columns]
        if cols_to_drop:
            X_transformed = X_transformed.drop(columns=cols_to_drop)
        return X_transformed