# analisis_modelos.py – Versión Mejorada (Predicción de PRICE)

import os
import pandas as pd
import numpy as np
import pickle

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer

pd.set_option('display.max_columns', 200)

DATA_PATH = 'housing_data_CDMX_v2.csv'
MODEL_PATH = 'rf_model_price.pkl'
TARGET = 'log_price'   # usamos log del precio


# =====================================================
# 1) Cargar y limpiar datos
# =====================================================
def cargar_datos():
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"Archivo no encontrado: {DATA_PATH}")

    df = pd.read_csv(DATA_PATH)

    # Normalizar columnas
    df.columns = [c.strip() for c in df.columns]

    # Asegurar tipos numéricos
    numeric_cols = [
        'price', 'price_aprox_local_currency', 'price_aprox_usd',
        'surface_total_in_m2', 'surface_covered_in_m2',
        'rooms', 'bathrooms', 'bedrooms', 'garages'
    ]

    for c in numeric_cols:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors='coerce')

    # Eliminar filas sin precio o superficie
    df = df.dropna(subset=['price', 'surface_total_in_m2'])

    # Crear target log-transformado
    df['log_price'] = np.log1p(df['price'])

    # Eliminar outliers extremos (mejora enorme en R2)
    df = df[df['price'] < 50000000]           # 50 millones
    df = df[df['surface_total_in_m2'] < 1000] # superficies raras
    df = df[df['price'] > 10000]              # eliminar registros sospechosos

    df = df.reset_index(drop=True)
    return df


# =====================================================
# 2) Entrenamiento del modelo
# =====================================================
def entrenar_modelo(df):
    # VARIABLES NUMÉRICAS AMPLIADAS
    features_num = [
        'surface_total_in_m2',
        'surface_covered_in_m2',
        'rooms',
        'bathrooms',
        'bedrooms',
        'garages',
        'price_aprox_usd'
    ]
    features_num = [c for c in features_num if c in df.columns]

    # VARIABLES CATEGÓRICAS
    features_cat = []
    if 'property_type' in df.columns:
        features_cat.append('property_type')
    if 'operation' in df.columns:
        features_cat.append('operation')
    if 'places' in df.columns:
        features_cat.append('places')

    X = df[features_num + features_cat].copy()
    y = df[TARGET].values  # log del precio

    # Preprocesamiento
    num_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='median')),
        ('scaler', StandardScaler())
    ])

    cat_pipe = Pipeline([
        ('imputer', SimpleImputer(strategy='constant', fill_value='missing')),
        ('ohe', OneHotEncoder(handle_unknown='ignore'))
    ])

    preprocessor = ColumnTransformer([
        ('num', num_pipe, features_num),
        ('cat', cat_pipe, features_cat)
    ])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Random Forest mejorado
    rf = RandomForestRegressor(
        n_estimators=400,
        max_depth=25,
        min_samples_split=5,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=42
    )

    model = Pipeline([
        ('pre', preprocessor),
        ('rf', rf)
    ])

    # Entrenamiento
    model.fit(X_train, y_train)

    # Predicción (en log)
    y_pred_log = model.predict(X_test)

    # Convertir predicciones a precio real
    y_test_real = np.expm1(y_test)
    y_pred_real = np.expm1(y_pred_log)

    # MÉTRICAS FINALES (espacio original)
    rmse = np.sqrt(mean_squared_error(y_test_real, y_pred_real))
    mae = mean_absolute_error(y_test_real, y_pred_real)
    r2 = r2_score(y_test_real, y_pred_real)

    print("\n=== Métricas del MODELO (Precio real) ===")
    print("RMSE:", rmse)
    print("MAE:", mae)
    print("R2:", r2)

    # Guardar modelo
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(model, f)

    print(f"\nModelo guardado en: {MODEL_PATH}")

    return model, (rmse, mae, r2), features_num, features_cat


# =====================================================
# 3) Importancia de características
# =====================================================
def importancia_caracteristicas(model, features_num, features_cat):
    try:
        ohe = model.named_steps['pre'].named_transformers_['cat'].named_steps['ohe']
        cat_names = list(ohe.get_feature_names_out(features_cat))
    except:
        cat_names = []

    feat_names = features_num + cat_names
    importances = model.named_steps['rf'].feature_importances_

    imp = pd.Series(importances, index=feat_names).sort_values(ascending=False)
    print("\n=== Importancia de características ===")
    print(imp.head(20))
    return imp


# =====================================================
# EJECUCIÓN COMPLETA
# =====================================================
def ejecutar_analisis():
    print("Cargando datos...")
    df = cargar_datos()

    print("Entrenando modelo...")
    model, metrics, num_vars, cat_vars = entrenar_modelo(df)

    print("Calculando importancia de características...")
    importancia_caracteristicas(model, num_vars, cat_vars)

    return df, model
def rf_feature_importances(rf_pipe, features_num, features_cat):
    """Obtiene importancia de características del Random Forest"""
    try:
        ohe_step = rf_pipe.named_steps['pre'].named_transformers_['cat'].named_steps['ohe']
        cat_names = list(ohe_step.get_feature_names_out(features_cat)) if hasattr(ohe_step, 'get_feature_names_out') else []
        feat_names = list(features_num) + cat_names
        importances = rf_pipe.named_steps['model'].feature_importances_
        imp_df = pd.Series(importances, index=feat_names).sort_values(ascending=False)
        
        # Crear DataFrame más amigable para visualización
        imp_df_clean = imp_df.reset_index()
        imp_df_clean.columns = ['feature', 'importance']
        
        # Limpiar nombres de características one-hot encoded
        imp_df_clean['feature'] = imp_df_clean['feature'].str.replace('property_type_', 'Tipo: ')
        imp_df_clean['feature'] = imp_df_clean['feature'].str.replace('places_', 'Lugar: ')
        imp_df_clean['feature'] = imp_df_clean['feature'].str.replace('_', ' ')
        
        return imp_df, imp_df_clean
        
    except Exception as e:
        print('Could not get feature importances:', e)
        return None, None



if __name__ == "__main__":
    ejecutar_analisis()
