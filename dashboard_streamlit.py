# dashboard_streamlit.py -- Versión FINAL con fix de columnas faltantes y análisis de variables

import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
import pickle
from analisis_modelos import cargar_datos

MODEL_PATH = "rf_model_price.pkl"
TARGET = "price"

# ======================================================
# CACHE
# ======================================================

@st.cache_data
def cargar_datos_cached():
    return cargar_datos()

@st.cache_resource
def cargar_modelo_rf():
    try:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        st.success("✅ Modelo PRECIO cargado exitosamente")
        return model
    except Exception as e:
        st.error(f"❌ No se pudo cargar el modelo: {e}")
        return None


@st.cache_data
def cargar_importancias_modelo():
    """Carga las importancias de características desde el modelo - VERSIÓN CORREGIDA"""
    try:
        # Cargar el modelo
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)
        
        st.info("🔍 Analizando estructura del modelo...")
        
        # DEBUG: Mostrar estructura del modelo
        #st.sidebar.write("🔧 Debug - Estructura del modelo:")
        #st.sidebar.write(f"Steps del pipeline: {list(model.named_steps.keys())}")
        
        # Verificar si es un pipeline de sklearn
        if hasattr(model, 'named_steps'):
            # Intentar diferentes formas de acceder al preprocesador
            preprocessor = None
            if 'pre' in model.named_steps:
                preprocessor = model.named_steps['pre']
            elif 'preprocessor' in model.named_steps:
                preprocessor = model.named_steps['preprocessor']
            elif 'columntransformer' in model.named_steps:
                preprocessor = model.named_steps['columntransformer']
            
            if preprocessor is None:
                # Si no encontramos preprocesador, buscar directamente
                for step_name, step in model.named_steps.items():
                    if hasattr(step, 'transformers_') or hasattr(step, 'get_feature_names_out'):
                        preprocessor = step
                        break
            
            if preprocessor is None:
                st.error("No se pudo encontrar el preprocesador en el pipeline")
                return None
                
           # st.sidebar.write(f"Tipo de preprocesador: {type(preprocessor)}")
            
            # Obtener el modelo final
            rf_model = None
            if 'model' in model.named_steps:
                rf_model = model.named_steps['model']
            elif 'regressor' in model.named_steps:
                rf_model = model.named_steps['regressor']
            elif 'classifier' in model.named_steps:
                rf_model = model.named_steps['classifier']
            else:
                # Buscar cualquier estimador que tenga feature_importances_
                for step_name, step in model.named_steps.items():
                    if hasattr(step, 'feature_importances_'):
                        rf_model = step
                        break
            
            if rf_model is None:
                st.error("No se pudo encontrar el modelo Random Forest en el pipeline")
                return None
                
            #st.sidebar.write(f"Tipo de modelo: {type(rf_model)}")
            
            # Obtener nombres de características
            feature_names = []
            
            # Método 1: Usar get_feature_names_out si está disponible
            if hasattr(preprocessor, 'get_feature_names_out'):
                try:
                    feature_names = list(preprocessor.get_feature_names_out())
                    #st.sidebar.write("✅ Nombres obtenidos via get_feature_names_out()")
                except Exception as e:
                    st.sidebar.write(f"❌ Error con get_feature_names_out: {e}")
            
            # Método 2: Si no funciona, construir manualmente
            if not feature_names and hasattr(preprocessor, 'transformers_'):
                st.sidebar.write("🔨 Construyendo nombres manualmente...")
                feature_names = []
                
                for name, transformer, columns in preprocessor.transformers_:
                    if name == 'remainder' and transformer == 'drop':
                        continue
                    
                    if hasattr(transformer, 'get_feature_names_out'):
                        # Para one-hot encoding
                        try:
                            transformed_names = list(transformer.get_feature_names_out(columns))
                            feature_names.extend(transformed_names)
                        except:
                            feature_names.extend(columns)
                    else:
                        # Para transformadores numéricos
                        feature_names.extend(columns)
            
            # Método 3: Último recurso - usar nombres genéricos
            if not feature_names:
                n_features = len(rf_model.feature_importances_)
                feature_names = [f'feature_{i}' for i in range(n_features)]
                st.sidebar.write("⚠️ Usando nombres genéricos de características")
            
            # Obtener importancias
            importances = rf_model.feature_importances_
            
            # Crear DataFrame
            imp_df = pd.DataFrame({
                'feature': feature_names,
                'importance': importances
            }).sort_values('importance', ascending=False)
            
            # Limpiar nombres para visualización
            imp_df['feature_clean'] = imp_df['feature'].astype(str)
            imp_df['feature_clean'] = imp_df['feature_clean'].str.replace('property_type_', 'Tipo: ')
            imp_df['feature_clean'] = imp_df['feature_clean'].str.replace('places_', 'Lugar: ')
            imp_df['feature_clean'] = imp_df['feature_clean'].str.replace('num__', '')
            imp_df['feature_clean'] = imp_df['feature_clean'].str.replace('cat__', '')
            imp_df['feature_clean'] = imp_df['feature_clean'].str.replace('_', ' ')
            
            #st.sidebar.write(f"✅ Importancias cargadas: {len(imp_df)} características")
            return imp_df
            
        else:
            # Si no es un pipeline, asumir que es el modelo directamente
            st.sidebar.write("🔧 Modelo directo (sin pipeline)")
            if hasattr(model, 'feature_importances_'):
                n_features = len(model.feature_importances_)
                feature_names = [f'feature_{i}' for i in range(n_features)]
                
                imp_df = pd.DataFrame({
                    'feature': feature_names,
                    'importance': model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                imp_df['feature_clean'] = imp_df['feature']
                return imp_df
            else:
                st.error("El modelo cargado no tiene feature_importances_")
                return None
                
    except Exception as e:
        st.error(f"❌ Error cargando importancias: {e}")
        st.error("💡 Tip: Verifica que el modelo sea un Random Forest con pipeline de sklearn")
        return None


# ======================================================
# VISUALIZACIONES
# ======================================================

def plot_hist_price(df):
    fig = px.histogram(df, x="price", nbins=80, title="Distribución del Precio Total")
    return fig

def plot_price_vs_surface(df):
    if "surface_total_in_m2" in df.columns:
        sample = df.sample(min(4000, len(df)))
        fig = px.scatter(
            sample,
            x="surface_total_in_m2",
            y="price",
            hover_data=["property_type", "places"],
            title="Precio vs Superficie Total"
        )
        return fig
    return None

def top_places_by_price(df, top_n=10):
    if "places" in df.columns:
        top = df.groupby("places")["price"].median().sort_values(
            ascending=False).head(top_n).reset_index()
        fig = px.bar(top, x="places", y="price",
                     title=f"Top {top_n} lugares por precio mediano")
        return fig, top
    return None, None

def plot_feature_importances(imp_df, top_n=15):
    """Crea gráfica de barras horizontal con las principales variables"""
    if imp_df is None:
        return None
    
    top_features = imp_df.head(top_n)
    
    fig = go.Figure()
    
    fig.add_trace(go.Bar(
        y=top_features['feature_clean'],
        x=top_features['importance'],
        orientation='h',
        marker=dict(
            color=top_features['importance'],
            colorscale='Viridis',
            showscale=True
        ),
        text=top_features['importance'].round(4),
        textposition='auto',
    ))
    
    fig.update_layout(
        title=f'Top {top_n} Variables Más Importantes en el Modelo Random Forest',
        xaxis_title='Importancia',
        yaxis_title='Variable',
        height=600,
        showlegend=False,
        yaxis=dict(autorange="reversed")  # Para que la más importante quede arriba
    )
    
    return fig


def mostrar_detalles_caracteristicas(imp_df):
    """Muestra información detallada sobre las características"""
    if imp_df is None:
        return
    
    st.subheader("📋 Detalles de las Características")
    
    # Dividir en numéricas y categóricas
    numeric_features = ['surface_total_in_m2', 'surface_covered_in_m2', 'rooms', 'bathrooms', 'bedrooms', 'garages']
    categorical_features = [f for f in imp_df['feature'] if f.startswith(('property_type', 'places'))]
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.write("**Características Numéricas:**")
        numeric_imp = imp_df[imp_df['feature'].isin(numeric_features)]
        if not numeric_imp.empty:
            for _, row in numeric_imp.iterrows():
                st.write(f"- {row['feature_clean']}: {row['importance']:.4f}")
        else:
            st.write("No se encontraron características numéricas")
    
    with col2:
        st.write("**Características Categóricas (Top 5):**")
        cat_imp = imp_df[imp_df['feature'].isin(categorical_features)].head(5)
        if not cat_imp.empty:
            for _, row in cat_imp.iterrows():
                st.write(f"- {row['feature_clean']}: {row['importance']:.4f}")
        else:
            st.write("No se encontraron características categóricas")

# ======================================================
# DASHBOARD
# ======================================================

def run_streamlit_app():
    st.set_page_config(page_title="CDMX Housing -- PRICE Model", layout="wide")
    st.title("🏠 Predicción de Precios Inmobiliarios en CDMX (PRICE)")
    
    # Cargar datos
    with st.spinner("Cargando datos..."):
        df = cargar_datos_cached()
    
    # ======================================================
    # SIDEBAR FILTROS
    # ======================================================
    st.sidebar.header("🔧 Filtros")
    min_area = int(df["surface_total_in_m2"].min())
    max_area = int(df["surface_total_in_m2"].quantile(0.99))
    area_range = st.sidebar.slider(
        "Superficie total (m²)",
        min_value=min_area,
        max_value=max_area,
        value=(min_area, max_area)
    )

    min_p = int(df["price"].min())
    max_p = int(df["price"].quantile(0.99))
    price_range = st.sidebar.slider(
        "Precio total (MXN)",
        min_value=min_p,
        max_value=max_p,
        value=(min_p, max_p)
    )

    prop_types = df["property_type"].dropna().unique().tolist()
    selected_types = st.sidebar.multiselect(
        "Tipo de propiedad",
        prop_types,
        default=prop_types[:2] if len(prop_types) >= 2 else prop_types
    )

    # Aplicar filtros
    df_f = df[
        (df["surface_total_in_m2"].between(area_range[0], area_range[1])) &
        (df["price"].between(price_range[0], price_range[1]))
    ]
    if selected_types:
        df_f = df_f[df_f["property_type"].isin(selected_types)]
    
    # ======================================================
    # KPIs
    # ======================================================
    st.subheader("📊 Métricas Generales")
    col1, col2, col3 = st.columns(3)
    col1.metric("📌 Listados", len(df_f))
    col2.metric("💰 Precio mediano", f"${df_f['price'].median():,.0f}")
    col3.metric("📐 Superficie mediana", f"{df_f['surface_total_in_m2'].median():.1f} m²")
    
    # ======================================================
    # VISUALIZACIONES
    # ======================================================
    st.markdown("---")
    st.subheader("📈 Distribución del precio total")
    st.plotly_chart(plot_hist_price(df_f), use_container_width=True)
    
    st.subheader("🔄 Precio vs Superficie Total")
    fig_scatter = plot_price_vs_surface(df_f)
    if fig_scatter:
        st.plotly_chart(fig_scatter, use_container_width=True)
    
    st.subheader("🏆 Top lugares por precio")
    fig_top, table_top = top_places_by_price(df_f)
    if fig_top:
        st.plotly_chart(fig_top, use_container_width=True)
        st.dataframe(table_top)
    
    # ======================================================
    # NUEVA SECCIÓN: IMPORTANCIA DE VARIABLES
    # ======================================================
    st.markdown("---")
    st.subheader("🔍 Análisis del Modelo - Variables Más Importantes")
    
    with st.spinner("Analizando importancia de variables..."):
        imp_df = cargar_importancias_modelo()
    
    if imp_df is not None:
        # Selector para número de variables a mostrar
        top_n = st.slider(
            "Número de variables principales a mostrar:",
            min_value=5,
            max_value=min(30, len(imp_df)),
            value=15
        )
        
        # Gráfica de importancias
        fig_importance = plot_feature_importances(imp_df, top_n)
        if fig_importance:
            st.plotly_chart(fig_importance, use_container_width=True)
        
        # Mostrar detalles
        mostrar_detalles_caracteristicas(imp_df)
        
        # Opción para descargar los datos de importancia
        st.download_button(
            label="📥 Descargar datos de importancia",
            data=imp_df.to_csv(index=False),
            file_name="importancia_variables_modelo.csv",
            mime="text/csv"
        )
    else:
        st.warning("No se pudieron cargar las importancias de las variables del modelo.")
    
    # ======================================================
    # PREDICCIÓN
    # ======================================================
    st.markdown("---")
    st.subheader("🔮 Estimador de Precio")
    model = cargar_modelo_rf()
    
    with st.form("form_pred"):
        col1, col2, col3 = st.columns(3)
        with col1:
            s_total = st.number_input(
                "Superficie Total (m²)",
                min_value=1.0,
                value=float(df["surface_total_in_m2"].median())
            )
        with col2:
            s_cov = st.number_input(
                "Superficie Construida (m²)",
                min_value=1.0,
                value=float(df["surface_covered_in_m2"].median())
            )
        with col3:
            pt = st.selectbox("Tipo de propiedad", prop_types)
        rooms = st.number_input("Habitaciones", min_value=0, value=2)
        baths = st.number_input("Baños", min_value=0, value=1)
        beds = st.number_input("Recámaras", min_value=0, value=1)
        garages = st.number_input("Estacionamientos", min_value=0, value=0)
        submit = st.form_submit_button("🎯 Predecir precio")

    if submit and model is not None:
        try:
            # 🔥 Obtener columnas exactas del modelo
            columnas_esperadas = list(model.named_steps["pre"].feature_names_in_)
            # Crear diccionario con TODAS las columnas requeridas
            entrada = {col: None for col in columnas_esperadas}
            # Llenar columnas que el usuario sí proporciona
            entrada["surface_total_in_m2"] = s_total
            entrada["surface_covered_in_m2"] = s_cov
            entrada["rooms"] = rooms
            entrada["bathrooms"] = baths
            entrada["bedrooms"] = beds
            entrada["garages"] = garages
            entrada["property_type"] = pt
            # Columnas faltantes → llenar con valores por defecto
            if "price_aprox_usd" in columnas_esperadas:
                entrada["price_aprox_usd"] = df["price_aprox_usd"].median()
            if "operation" in columnas_esperadas:
                entrada["operation"] = df["operation"].mode()[0]
            if "places" in columnas_esperadas:
                entrada["places"] = df["places"].mode()[0]
            # DataFrame FINAL EXACTO
            X_in = pd.DataFrame([entrada])
            # Predicción en log → convertir
            pred_log = model.predict(X_in)[0]
            pred_real = np.expm1(pred_log)
            st.success(f"💰 **Precio estimado:** ${pred_real:,.0f} MXN")
        except Exception as e:
            st.error(f"❌ Error en la predicción: {e}")
    
    st.markdown("---")
    st.caption("Dashboard actualizado -- Modelo PRICE con análisis de variables importantes.")

if __name__ == "__main__":
    run_streamlit_app()
