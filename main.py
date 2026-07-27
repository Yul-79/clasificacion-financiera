"""
Sistema de Clasificación Financiera - Análisis de Perfiles de Gasto
Autor: Ds Yul
Descripción: Script completo para clasificación de gastos y análisis de perfiles financieros
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
import re
import unicodedata
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# ==================== FASE 0: DISEÑO DEL ESQUEMA DE DATOS ====================

# Diccionario de conceptos por categoría (Mínimo 20 por categoría)
DICCIONARIO_CONCEPTOS = {
    'Alimentación': [
        'supermercado', 'Walmart', 'Soriana', 'Chedraui', 'Bodega Aurrera',
        'Comer', 'restaurante', 'tortilleria', 'panaderia', 'fruteria',
        'carniceria', 'pollo asado', 'quesadilla', 'tacos', 'mariscos',
        'OXXO', '7-Eleven', 'abarrotes', 'mercado', 'tiendita',
        'comida corrida', 'loncheria', 'neveria', 'jugueria'
    ],
    'Transporte': [
        'Uber', 'Did', 'gasolina', 'Magna', 'Premium', 'Diesel',
        'Metrobus', 'RTP', 'ECOBICI', 'taxi', 'caseta', 'peaje',
        'estacionamiento', 'valet parking', 'autopista', 'Tren Suburbano',
        'metro', 'camion', 'combi', 'pesero', 'mototaxi'
    ],
    'Salud': [
        'farmacia', 'doctor', 'dentista', 'hospital', 'clinica',
        'seguro', 'medicamento', 'receta', 'análisis', 'rayos x',
        'vacuna', 'psicologo', 'nutriologo', 'fisioterapia', 'optometria',
        'audiologia', 'cardiologia', 'pediatra', 'ginecologo', 'traumatologo'
    ],
    'Vivienda': [
        'renta', 'hipoteca', 'agua', 'luz', 'CFE', 'gas', 'internet',
        'telefono', 'mantenimiento', 'reparacion', 'plomeria', 'electricidad',
        'pintura', 'muebles', 'electrodomesticos', 'colchon', 'cortinas',
        'seguro hogar', 'predial', 'basura', 'jardineria'
    ],
    'Educación': [
        'colegio', 'universidad', 'cursos', 'libros', 'cuadernos',
        'lapiceros', 'mochila', 'computadora', 'tablet', 'pizarron',
        'tutorias', 'ingles', 'computacion', 'arte', 'musica',
        'deporte', 'actividades', 'excursiones', 'material', 'uniforme'
    ],
    'Ocio y Servicios': [
        'cine', 'teatro', 'concierto', 'evento', 'boletos',
        'suscripcion', 'Netflix', 'Disney+', 'HBO', 'Spotify',
        'videojuegos', 'playstation', 'xbox', 'gimnasio', 'spa',
        'salon', 'belleza', 'barberia', 'lavanderia', 'plaza'
    ]
}

# Variables macro del perfil
PERFIL_VARIABLES = {
    'ingresos_mensual': 0,
    'frecuencia_ahorro': 'Media',  # Baja/Media/Alta
    'nivel_endeudamiento': 0  # % de 0 a 100
}

# Reglas de perfil
def asignar_perfil(ingresos, ahorro, deuda):
    """
    Reglas de negocio para etiquetar perfiles financieros
    Saludable: Ahorro >= 20% y Deuda <= 30%
    En observación: Ahorro entre 10-20% o Deuda entre 30-60%
    En riesgo: Ahorro < 10% o Deuda > 60%
    """
    if ahorro >= 20 and deuda <= 30:
        return 'Saludable'
    elif (ahorro >= 10 and ahorro < 20) or (deuda > 30 and deuda <= 60):
        return 'En observación'
    else:
        return 'En riesgo'

# ==================== FASE 1: GENERACIÓN DE DATASETS SIMULADOS ====================

def generar_dataset_gastos(n_filas=300):
    """Genera Dataset A - Clasificación de Gastos con descripciones textuales"""
    np.random.seed(42)
    
    categorias = list(DICCIONARIO_CONCEPTOS.keys())
    registros = []
    
    for _ in range(n_filas):
        categoria = np.random.choice(categorias)
        concepto = np.random.choice(DICCIONARIO_CONCEPTOS[categoria])
        
        # Generar variaciones textuales
        variaciones = [
            f"compra {concepto}",
            f"pago {concepto}",
            concepto.upper(),
            concepto.lower(),
            concepto.title(),
            f"${concepto}",
            f"*{concepto}*",
            f"COMPRA EN {concepto.upper()}",
            f"pago con tarjeta en {concepto}"
        ]
        descripcion = np.random.choice(variaciones)
        
        # Generar montos realistas
        if categoria == 'Alimentación':
            monto = np.random.uniform(50, 800)
        elif categoria == 'Transporte':
            monto = np.random.uniform(20, 500)
        elif categoria == 'Salud':
            monto = np.random.uniform(100, 1500)
        elif categoria == 'Vivienda':
            monto = np.random.uniform(500, 5000)
        elif categoria == 'Educación':
            monto = np.random.uniform(100, 2000)
        else:  # Ocio y Servicios
            monto = np.random.uniform(50, 1000)
        
        registros.append({
            'descripcion': descripcion,
            'categoria': categoria,
            'monto': round(monto, 2)
        })
    
    df = pd.DataFrame(registros)
    
    # Asegurar balance
    for cat in categorias:
        if len(df[df['categoria'] == cat]) < 30:
            adicionales = 30 - len(df[df['categoria'] == cat])
            for _ in range(adicionales):
                concepto = np.random.choice(DICCIONARIO_CONCEPTOS[cat])
                df.loc[len(df)] = [
                    f"compra {concepto}",
                    cat,
                    round(np.random.uniform(50, 1000), 2)
                ]
    
    return df

def generar_dataset_perfiles(n_filas=400):
    """Genera Dataset B - Análisis de Perfil con etiquetas"""
    np.random.seed(42)
    
    registros = []
    
    # Rangos económicos realistas de México (Sueldos mensuales en pesos)
    rangos_ingresos = [
        (8000, 15000),  # Bajo
        (15000, 25000),  # Medio-bajo
        (25000, 40000),  # Medio
        (40000, 60000),  # Medio-alto
        (60000, 100000)  # Alto
    ]
    
    for _ in range(n_filas):
        # Seleccionar rango de ingreso
        rango = np.random.choice(len(rangos_ingresos))
        ingreso_min, ingreso_max = rangos_ingresos[rango]
        ingresos = np.random.randint(ingreso_min, ingreso_max)
        
        # Generar variables macro
        frecuencia_ahorro = np.random.choice(['Baja', 'Media', 'Alta'], p=[0.3, 0.4, 0.3])
        nivel_endeudamiento = np.random.uniform(0, 80)  # % de deuda
        
        # Asignar ahorro según frecuencia
        if frecuencia_ahorro == 'Baja':
            ahorro = np.random.uniform(5, 12)
        elif frecuencia_ahorro == 'Media':
            ahorro = np.random.uniform(12, 25)
        else:  # Alta
            ahorro = np.random.uniform(25, 40)
        
        # Asignar perfil
        perfil = asignar_perfil(ingresos, ahorro, nivel_endeudamiento)
        
        # Inyectar ruido aleatorio (5%)
        if np.random.random() < 0.05:
            perfiles = ['Saludable', 'En observación', 'En riesgo']
            perfil = np.random.choice([p for p in perfiles if p != perfil])
        
        registros.append({
            'ingresos_mensual': ingresos,
            'frecuencia_ahorro': frecuencia_ahorro,
            'nivel_endeudamiento': round(nivel_endeudamiento, 2),
            'porcentaje_ahorro': round(ahorro, 2),
            'perfil_financiero': perfil
        })
    
    return pd.DataFrame(registros)

# ==================== FASE 2: ANÁLISIS EXPLORATORIO DE DATOS (EDA) ====================

def realizar_eda(df_gastos, df_perfiles):
    """Realiza análisis exploratorio de datos"""
    
    print("=" * 60)
    print("ANÁLISIS EXPLORATORIO DE DATOS (EDA)")
    print("=" * 60)
    
    # Información general de los datasets
    print("\n1. INFORMACIÓN DE DATASETS:")
    print(f"Dataset A (Gastos): {len(df_gastos)} registros")
    print(f"Dataset B (Perfiles): {len(df_perfiles)} registros")
    
    # Verificar datos faltantes
    print("\n2. VERIFICACIÓN DE DATOS FALTANTES:")
    print("Dataset A:")
    print(df_gastos.isnull().sum())
    print("\nDataset B:")
    print(df_perfiles.isnull().sum())
    
    # Distribución de categorías de gastos
    print("\n3. DISTRIBUCIÓN DE CATEGORÍAS:")
    distribucion = df_gastos['categoria'].value_counts()
    print(distribucion)
    
    # Estadísticas de montos por categoría
    print("\n4. ESTADÍSTICAS DE MONTOS POR CATEGORÍA:")
    print(df_gastos.groupby('categoria')['monto'].describe())
    
    # Análisis de perfiles
    print("\n5. DISTRIBUCIÓN DE PERFILES FINANCIEROS:")
    print(df_perfiles['perfil_financiero'].value_counts(normalize=True) * 100)
    
    # Crear visualizaciones
    fig, axes = plt.subplots(2, 3, figsize=(15, 10))
    
    # Gráfico 1: Distribución de categorías
    ax1 = axes[0, 0]
    df_gastos['categoria'].value_counts().plot(kind='bar', ax=ax1, color='skyblue')
    ax1.set_title('Distribución de Categorías de Gasto')
    ax1.set_xlabel('Categoría')
    ax1.set_ylabel('Frecuencia')
    ax1.tick_params(axis='x', rotation=45)
    
    # Gráfico 2: Boxplot de montos por categoría
    ax2 = axes[0, 1]
    df_gastos.boxplot(column='monto', by='categoria', ax=ax2)
    ax2.set_title('Montos por Categoría')
    ax2.set_xlabel('Categoría')
    ax2.set_ylabel('Monto ($)')
    ax2.tick_params(axis='x', rotation=45)
    
    # Gráfico 3: Distribución de ingresos
    ax3 = axes[0, 2]
    df_perfiles['ingresos_mensual'].hist(bins=30, ax=ax3, color='lightgreen')
    ax3.set_title('Distribución de Ingresos Mensuales')
    ax3.set_xlabel('Ingresos ($)')
    ax3.set_ylabel('Frecuencia')
    
    # Gráfico 4: Relación ahorro vs deuda
    ax4 = axes[1, 0]
    scatter = ax4.scatter(df_perfiles['porcentaje_ahorro'], 
                         df_perfiles['nivel_endeudamiento'],
                         c=df_perfiles['perfil_financiero'].map({
                             'Saludable': 'green',
                             'En observación': 'yellow',
                             'En riesgo': 'red'
                         }),
                         alpha=0.6)
    ax4.set_title('Ahorro vs Endeudamiento')
    ax4.set_xlabel('Porcentaje de Ahorro (%)')
    ax4.set_ylabel('Nivel de Endeudamiento (%)')
    
    # Gráfico 5: Distribución de perfiles
    ax5 = axes[1, 1]
    df_perfiles['perfil_financiero'].value_counts().plot(kind='pie', ax=ax5, autopct='%1.1f%%')
    ax5.set_title('Distribución de Perfiles Financieros')
    
    # Gráfico 6: Relación ingresos vs deuda
    ax6 = axes[1, 2]
    ax6.scatter(df_perfiles['ingresos_mensual'], 
                df_perfiles['nivel_endeudamiento'],
                alpha=0.5, color='purple')
    ax6.set_title('Ingresos vs Endeudamiento')
    ax6.set_xlabel('Ingresos Mensuales ($)')
    ax6.set_ylabel('Nivel de Endeudamiento (%)')
    
    plt.tight_layout()
    plt.show()
    
    return fig

# ==================== FASE 3: PROCESAMIENTO DE VARIABLES TEXTUALES ====================

def limpiar_texto(texto):
    """Limpia y estandariza texto para NLP"""
    if pd.isna(texto):
        return ""
    
    # Convertir a minúsculas
    texto = str(texto).lower()
    
    # Eliminar acentos
    texto = unicodedata.normalize('NFKD', texto).encode('ASCII', 'ignore').decode('utf-8')
    
    # Eliminar caracteres especiales y puntuación
    texto = re.sub(r'[^a-z0-9\s]', ' ', texto)
    
    # Eliminar espacios múltiples
    texto = re.sub(r'\s+', ' ', texto).strip()
    
    return texto

def procesar_variables_textuales(df_gastos):
    """Procesa las variables textuales con TF-IDF"""
    print("\n" + "=" * 60)
    print("PROCESAMIENTO DE VARIABLES TEXTUALES")
    print("=" * 60)
    
    # Limpiar texto
    df_gastos['descripcion_limpia'] = df_gastos['descripcion'].apply(limpiar_texto)
    
    print("\nEjemplos de texto limpio:")
    for i in range(5):
        print(f"Original: {df_gastos.iloc[i]['descripcion']}")
        print(f"Limpio:   {df_gastos.iloc[i]['descripcion_limpia']}")
        print()
    
    # Vectorización TF-IDF
    vectorizer = TfidfVectorizer(max_features=100, stop_words='english')
    
    # Separar características y etiquetas
    X = df_gastos['descripcion_limpia']
    y = df_gastos['categoria']
    
    # Transformar texto a vectores
    X_tfidf = vectorizer.fit_transform(X)
    
    print(f"\nDimensiones de la matriz TF-IDF: {X_tfidf.shape}")
    print(f"Número de características: {len(vectorizer.get_feature_names_out())}")
    
    # Mostrar características más importantes
    feature_names = vectorizer.get_feature_names_out()
    print("\nTop 10 características TF-IDF:")
    for i in range(10):
        print(f"  {i+1}. {feature_names[i]}")
    
    return vectorizer, X_tfidf, df_gastos

# ==================== FASE 4: INGENIERÍA DE ATRIBUTOS ====================

def ingenieria_atributos(df_gastos, df_perfiles):
    """Realiza ingeniería de atributos para ambos datasets"""
    print("\n" + "=" * 60)
    print("INGENIERÍA DE ATRIBUTOS")
    print("=" * 60)
    
    # Dataset A - Crear atributos de texto
    df_gastos['longitud_descripcion'] = df_gastos['descripcion'].str.len()
    df_gastos['palabras_descripcion'] = df_gastos['descripcion_limpia'].str.split().str.len()
    df_gastos['tiene_moneda'] = df_gastos['descripcion'].str.contains('\$|MXN|pesos', case=False).astype(int)
    
    print("Nuevos atributos creados para Dataset A:")
    print(df_gastos[['descripcion', 'longitud_descripcion', 'palabras_descripcion', 'tiene_moneda']].head())
    
    # Dataset B - Crear atributos compuestos
    df_perfiles['ratio_ahorro_ingreso'] = df_perfiles['porcentaje_ahorro'] / 100
    df_perfiles['capacidad_ahorro'] = df_perfiles['ingresos_mensual'] * df_perfiles['ratio_ahorro_ingreso']
    df_perfiles['deuda_absoluta'] = df_perfiles['ingresos_mensual'] * (df_perfiles['nivel_endeudamiento'] / 100)
    df_perfiles['indice_financiero'] = (df_perfiles['porcentaje_ahorro'] / (df_perfiles['nivel_endeudamiento'] + 1))
    
    print("\nNuevos atributos creados para Dataset B:")
    print(df_perfiles[['ingresos_mensual', 'porcentaje_ahorro', 'nivel_endeudamiento', 
                     'capacidad_ahorro', 'indice_financiero']].head())
    
    return df_gastos, df_perfiles

# ==================== FASE 5: ENTRENAMIENTO Y EVALUACIÓN ====================

def entrenar_modelo_gastos(X_tfidf, y, df_gastos):
    """Entrena modelo para clasificación de gastos"""
    print("\n" + "=" * 60)
    print("ENTRENAMIENTO DE MODELO - CLASIFICACIÓN DE GASTOS")
    print("=" * 60)
    
    # Dividir datos
    X_train, X_test, y_train, y_test = train_test_split(
        X_tfidf, y, test_size=0.3, random_state=42
    )
    
    # Entrenar Random Forest
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)
    
    # Evaluar
    y_pred = model.predict(X_test)
    
    print("\nReporte de Clasificación:")
    print(classification_report(y_test, y_pred))
    
    print("\nMatriz de Confusión:")
    print(confusion_matrix(y_test, y_pred))
    
    # Importancia de características
    feature_names = df_gastos['descripcion_limpia'].iloc[:100]  # Simplificado
    importancias = pd.DataFrame({
        'feature': range(len(model.feature_importances_)),
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False).head(10)
    
    print("\nTop 10 características más importantes:")
    print(importancias)
    
    return model

def analizar_perfiles(df_perfiles):
    """Analiza los perfiles financieros"""
    print("\n" + "=" * 60)
    print("ANÁLISIS DE PERFILES FINANCIEROS")
    print("=" * 60)
    
    # Estadísticas por perfil
    for perfil in df_perfiles['perfil_financiero'].unique():
        subset = df_perfiles[df_perfiles['perfil_financiero'] == perfil]
        print(f"\n{perfil}:")
        print(f"  Ingresos promedio: ${subset['ingresos_mensual'].mean():,.2f}")
        print(f"  Ahorro promedio: {subset['porcentaje_ahorro'].mean():.2f}%")
        print(f"  Endeudamiento promedio: {subset['nivel_endeudamiento'].mean():.2f}%")
        print(f"  Capacidad de ahorro: ${subset['capacidad_ahorro'].mean():,.2f}")
        print(f"  Número de perfiles: {len(subset)}")
    
    # Correlaciones
    print("\nCorrelaciones:")
    correlaciones = df_perfiles[['ingresos_mensual', 'porcentaje_ahorro', 
                                'nivel_endeudamiento', 'capacidad_ahorro']].corr()
    print(correlaciones)
    
    return

# ==================== FUNCIÓN PRINCIPAL ====================

def main():
    """Función principal que ejecuta todo el pipeline"""
    print("=" * 80)
    print("SISTEMA DE CLASIFICACIÓN FINANCIERA - PIPELINE COMPLETO")
    print("=" * 80)
    print(f"Inicio: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    
    # Fase 1: Generación de datasets
    print("\n" + "=" * 80)
    print("FASE 1: GENERACIÓN DE DATASETS SIMULADOS")
    print("=" * 80)
    
    df_gastos = generar_dataset_gastos(350)
    print(f"Dataset A generado: {len(df_gastos)} registros")
    print(f"Categorías: {df_gastos['categoria'].unique()}")
    
    df_perfiles = generar_dataset_perfiles(450)
    print(f"Dataset B generado: {len(df_perfiles)} registros")
    print(f"Perfiles: {df_perfiles['perfil_financiero'].unique()}")
    
    # Fase 2: EDA
    realizar_eda(df_gastos, df_perfiles)
    
    # Fase 3: Procesamiento de texto
    vectorizer, X_tfidf, df_gastos = procesar_variables_textuales(df_gastos)
    
    # Fase 4: Ingeniería de atributos
    df_gastos, df_perfiles = ingenieria_atributos(df_gastos, df_perfiles)
    
    # Fase 5: Entrenamiento y análisis
    model = entrenar_modelo_gastos(X_tfidf, df_gastos['categoria'], df_gastos)
    analizar_perfiles(df_perfiles)
    
    # Guardar resultados
    print("\n" + "=" * 80)
    print("GUARDANDO RESULTADOS")
    print("=" * 80)
    
    df_gastos.to_csv('dataset_gastos.csv', index=False)
    df_perfiles.to_csv('dataset_perfiles.csv', index=False)
    print("✓ Datasets guardados como CSV")
    
    print(f"\nFin: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("=" * 80)
    print("PROCESO COMPLETADO CON ÉXITO")

# ==================== EJECUCIÓN ====================

if __name__ == "__main__":
    main()