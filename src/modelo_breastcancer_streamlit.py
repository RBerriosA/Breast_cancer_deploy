import streamlit as st
from PIL import Image
import pandas as pd
import time
import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.base import BaseEstimator, TransformerMixin

# Removemos las importaciones de sys y os que pueden causar problemas

class PretrainedScaler(BaseEstimator, TransformerMixin):
    """Transformador que usa un scaler preentrenado"""
    def __init__(self, scaler_path):
        self.scaler_path = scaler_path
        self.scaler = None
    
    def fit(self, X, y=None):
        # Cargar el scaler preentrenado
        self.scaler = joblib.load(self.scaler_path)
        return self
    
    def transform(self, X):
        if self.scaler is None:
            self.scaler = joblib.load(self.scaler_path)
        return self.scaler.transform(X)

class PretrainedPCASelector(BaseEstimator, TransformerMixin):
    """Transformador que usa un PCA preentrenado y selecciona n componentes"""
    def __init__(self, pca_path, n_components=10):
        self.pca_path = pca_path
        self.n_components = n_components
        self.pca = None
    
    def fit(self, X, y=None):
        # Cargar el PCA preentrenado
        self.pca = joblib.load(self.pca_path)
        return self
    
    def transform(self, X):
        if self.pca is None:
            self.pca = joblib.load(self.pca_path)
        
        # Transformar usando el PCA completo
        X_pca = self.pca.transform(X)
        
        # Seleccionar solo los primeros n_components
        return X_pca[:, :self.n_components]
    
    def get_feature_names_out(self, input_features=None):
        """Devuelve los nombres de las features de salida"""
        return [f'PC{i+1}' for i in range(self.n_components)]

def prediccion_breast_cancer(pipeline, datos_nuevos):
    """
    Función para hacer predicciones de breast cancer
    """
    # Hacer copia para no modificar los datos originales
    datos_procesados = datos_nuevos.copy()
    
    # Eliminar columnas innecesarias si existen
    cols_to_drop = ['id', 'Id', 'ID', 'Unnamed: 0']
    for col in cols_to_drop:
        if col in datos_procesados.columns:
            datos_procesados = datos_procesados.drop(col, axis=1)
    
    # Hacer predicciones
    predicciones = pipeline.predict(datos_procesados)
    probabilidades = pipeline.predict_proba(datos_procesados)
    
    return predicciones, probabilidades, datos_procesados

# Configuración de la página
st.set_page_config(
    page_title="Predictor Breast Cancer",
    page_icon="🩺",
    layout="wide"
)

# Diseño de la interfaz
st.title("🩺 Predictor de Breast Cancer")
st.markdown("### Modelo de Machine Learning para Detección Temprana")

# Cargar logo si existe
try:
    # Ajustada para estar en el mismo nivel que el script
    image = Image.open('src/images/datapath-logo.png')
    st.image(image, use_container_width=True)
except:
    st.info("💡 Agrega un logo en 'images/datapath-logo.png' para personalizar la app")

# Sidebar para cargar archivo
st.sidebar.markdown("## 📁 Cargar Datos")
st.sidebar.markdown("Suba un archivo CSV con los datos de los pacientes")

uploaded_file = st.sidebar.file_uploader(
    "Seleccionar archivo CSV:", 
    type=['csv'],
    help="El archivo debe contener las features necesarias para la predicción"
)

# Mostrar archivo cargado
if uploaded_file is not None:
    try:
        df_datos = pd.read_csv(uploaded_file)
        
        st.success(f"✅ Archivo cargado exitosamente: {df_datos.shape[0]} registros, {df_datos.shape[1]} columnas")
        
        # Mostrar vista previa
        st.markdown("### 👀 Vista Previa de los Datos")
        st.dataframe(df_datos.head(10), use_container_width=True)
        
        # Estadísticas básicas
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Registros", df_datos.shape[0])
        with col2:
            st.metric("Total Columnas", df_datos.shape[1])
        with col3:
            st.metric("Valores Nulos", df_datos.isnull().sum().sum())
        with col4:
            st.metric("Columnas Numéricas", len(df_datos.select_dtypes(include=[np.number]).columns))
                
    except Exception as e:
        st.error(f"❌ Error al cargar el archivo: {str(e)}")

# Cargar el modelo
@st.cache_resource
def cargar_pipeline():
    try:
        # El pipeline está en el mismo directorio que el script
        pipeline = joblib.load('src/breastcancer_pipeline_complete.pkl')
        st.success("✅ Modelo cargado correctamente")
        return pipeline
    except Exception as e:
        st.error(f"❌ Error al cargar el modelo: {str(e)}")
        return None

pipeline_breast_cancer = cargar_pipeline()

# Botón para hacer predicciones
if st.sidebar.button("🚀 Realizar Predicciones", type="primary"):
    if uploaded_file is None:
        st.sidebar.error("❌ Primero debe cargar un archivo CSV")
    elif pipeline_breast_cancer is None:
        st.sidebar.error("❌ No se pudo cargar el modelo")
    else:
        with st.spinner('🔄 Procesando datos y realizando predicciones...'):
            
            predicciones, probabilidades, datos_procesados = prediccion_breast_cancer(
                pipeline_breast_cancer, df_datos
            )
            
            if predicciones is not None:
                time.sleep(1)  # Simular procesamiento
                st.success('✅ ¡Predicciones completadas!')
                
                # Mostrar resultados
                st.markdown("## 📊 Resultados de las Predicciones")
                
                # Métricas generales
                total_registros = len(predicciones)
                # Contar casos malignos (M)
                casos_malignos = int(np.sum(predicciones == 'M'))
                porcentaje_malignos = (casos_malignos / total_registros) * 100 if total_registros > 0 else 0
                
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric("Total Evaluados", total_registros)
                with col2:
                    st.metric("Casos Malignos", casos_malignos)
                with col3:
                    st.metric("% Malignos", f"{porcentaje_malignos:.1f}%")
                
                # Crear DataFrame de resultados
                df_resultados = datos_procesados.copy()
                # Las predicciones ya vienen como 'M' o 'B'
                df_resultados['prediccion'] = predicciones
                df_resultados['probabilidad_benigno'] = probabilidades[:, 0]
                df_resultados['probabilidad_maligno'] = probabilidades[:, 1]
                df_resultados['diagnostico'] = df_resultados['prediccion'].map({'B': 'Benigno', 'M': 'Maligno'})
                df_resultados['nivel_riesgo'] = pd.cut(
                    probabilidades[:, 1], 
                    bins=[0, 0.3, 0.7, 1.0], 
                    labels=['🟢 Bajo', '🟡 Medio', '🔴 Alto']
                )
                
                # Gráficos
                col1, col2 = st.columns(2)
                
                with col1:
                    st.markdown("### 📈 Distribución de Diagnósticos")
                    fig, ax = plt.subplots(figsize=(8, 6))
                    diagnostico_counts = df_resultados['diagnostico'].value_counts()
                    colors = ['#90EE90', '#FF6B6B']
                    diagnostico_counts.plot(kind='bar', ax=ax, color=colors, alpha=0.8)
                    ax.set_title('Distribución de Diagnósticos')
                    ax.set_xlabel('Diagnóstico')
                    ax.set_ylabel('Número de Casos')
                    plt.xticks(rotation=45)
                    st.pyplot(fig)
                
                with col2:
                    st.markdown("### 📊 Distribución de Probabilidades")
                    fig, ax = plt.subplots(figsize=(8, 6))
                    ax.hist(probabilidades[:, 1], bins=30, alpha=0.7, color='lightcoral', edgecolor='black')
                    ax.axvline(x=0.5, color='red', linestyle='--', label='Umbral de Decisión')
                    ax.set_title('Distribución de Probabilidades de Malignidad')
                    ax.set_xlabel('Probabilidad de Malignidad')
                    ax.set_ylabel('Frecuencia')
                    ax.legend()
                    st.pyplot(fig)
                
                # Tabla de resultados detallados
                st.markdown("### 📋 Resultados Detallados")
                
                # Filtros
                col1, col2 = st.columns(2)
                with col1:
                    filtro_diagnostico = st.selectbox(
                        "Filtrar por diagnóstico:",
                        ["Todos", "Benigno", "Maligno"]
                    )
                with col2:
                    columnas_mostrar = ['prediccion', 'diagnostico', 'probabilidad_maligno', 'nivel_riesgo']
                    columnas_disponibles = [col for col in columnas_mostrar if col in df_resultados.columns]
                    mostrar_columnas = st.multiselect(
                        "Columnas a mostrar:",
                        df_resultados.columns.tolist(),
                        default=columnas_disponibles
                    )
                
                # Aplicar filtros
                df_filtrado = df_resultados.copy()
                if filtro_diagnostico != "Todos":
                    df_filtrado = df_filtrado[df_filtrado['diagnostico'] == filtro_diagnostico]
                
                if mostrar_columnas:
                    df_filtrado = df_filtrado[mostrar_columnas]
                
                st.dataframe(df_filtrado, use_container_width=True)
                
                # Botón de descarga
                csv = df_resultados.to_csv(index=False).encode('utf-8')
                st.download_button(
                    label="💾 Descargar Resultados Completos (CSV)",
                    data=csv,
                    file_name='predicciones_breast_cancer.csv',
                    mime='text/csv',
                )
                
                # Recomendaciones
                st.markdown("### 💡 Recomendaciones")
                if porcentaje_malignos > 20:
                    st.warning("⚠️ Alto porcentaje de casos malignos detectados. Se recomienda revisión médica prioritaria.")
                elif porcentaje_malignos > 10:
                    st.info("ℹ️ Porcentaje moderado de casos malignos. Seguimiento médico recomendado.")
                else:
                    st.success("✅ Bajo porcentaje de casos malignos. Mantener controles preventivos regulares.")

# Footer
st.markdown("---")
st.markdown("🔬 **Modelo de Machine Learning para Detección de Breast Cancer**")
st.markdown("📧 Desarrollado con ❤️ usando Streamlit y Scikit-learn")