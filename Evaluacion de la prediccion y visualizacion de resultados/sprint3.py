import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import mean_absolute_error, root_mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

# Configuración visual profesional
sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams['figure.dpi'] = 150

# ==============================================================================
# 1. CARGA Y REINDEXACIÓN HORARIA CONTINUA (2015 - 2024)
# ==============================================================================
print("1. Cargando Base_Horaria_y_Diaria_10_Anos.xlsx...")
df = pd.read_excel('Base_Horaria_y_Diaria_10_Anos.xlsx', sheet_name='Datos_Horarios')
df['DATE'] = pd.to_datetime(df['DATE'])
df = df.sort_values('DATE').drop_duplicates(subset=['DATE']).reset_index(drop=True)

# Convertir columnas relevantes a numérico
vars_num = ['PM10', 'O3', 'ET', 'RH', 'WS', 'WD', 'PP']
for col in vars_num:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Garantizar malla horaria continua (sin saltos ocultos entre filas)
malla_horaria = pd.date_range(start='2015-01-01 00:00:00', end='2024-12-31 23:00:00', freq='h')
df = df.set_index('DATE').reindex(malla_horaria)
df.index.name = 'DATE'
df = df.reset_index()

# ==============================================================================
# 2. INGENIERÍA DE CARACTERÍSTICAS (LAGS, ROLLING Y VARIABLES CÍCLICAS)
# ==============================================================================
print("2. Generando variables rezagadas (lags) y transformaciones cíclicas...")

df['AÑO'] = df['DATE'].dt.year
df['MES'] = df['DATE'].dt.month
df['HORA'] = df['DATE'].dt.hour
df['DIA_SEMANA'] = df['DATE'].dt.dayofweek

# Transformaciones cíclicas (Seno y Coseno para preservar continuidad 23h -> 00h y Dic -> Ene)
df['sin_hora'] = np.sin(2 * np.pi * df['HORA'] / 24)
df['cos_hora'] = np.cos(2 * np.pi * df['HORA'] / 24)
df['sin_mes'] = np.sin(2 * np.pi * df['MES'] / 12)
df['cos_mes'] = np.cos(2 * np.pi * df['MES'] / 12)

# Descomposición vectorial del viento
df['WS_sin'] = df['WS'] * np.sin(np.deg2rad(df['WD']))
df['WS_cos'] = df['WS'] * np.cos(np.deg2rad(df['WD']))

# Rezagos (Lags) de PM10: hora actual (t) hasta 24 horas atrás
lags_pm10 = [0, 1, 2, 3, 4, 6, 12, 24]
for lag in lags_pm10:
    df[f'PM10_lag_{lag}'] = df['PM10'].shift(lag)

# Estadísticas móviles (inercia reciente y tasa de cambio)
df['PM10_media_3h'] = df['PM10'].rolling(3).mean()
df['PM10_std_3h'] = df['PM10'].rolling(3).std()
df['PM10_media_24h'] = df['PM10'].rolling(24).mean()
df['PM10_diff_1h'] = df['PM10'] - df['PM10'].shift(1)

# Meteorología actual y rezagada 1 hora (excluyendo RS por baja cobertura en 2024)
for met in ['ET', 'RH', 'WS']:
    df[f'{met}_lag_0'] = df[met]
    df[f'{met}_lag_1'] = df[met].shift(1)

# Variables objetivo (Horizontes futuros: +1h, +2h y +3h)
for h in [1, 2, 3]:
    df[f'target_t+{h}'] = df['PM10'].shift(-h)

features = [
    'PM10_lag_0', 'PM10_lag_1', 'PM10_lag_2', 'PM10_lag_3', 'PM10_lag_4',
    'PM10_lag_6', 'PM10_lag_12', 'PM10_lag_24',
    'PM10_media_3h', 'PM10_std_3h', 'PM10_media_24h', 'PM10_diff_1h',
    'ET_lag_0', 'ET_lag_1', 'RH_lag_0', 'RH_lag_1', 'WS_lag_0', 'WS_lag_1',
    'WS_sin', 'WS_cos', 'sin_hora', 'cos_hora', 'sin_mes', 'cos_mes', 'DIA_SEMANA'
]
targets = ['target_t+1', 'target_t+2', 'target_t+3']

# División cronológica estricta (Train: 2015-2023 | Test: 2024 completo)
df_model = df.dropna(subset=features + targets).copy()
train_df = df_model[df_model['AÑO'] < 2024]
test_df = df_model[df_model['AÑO'] == 2024]

print(f"   -> Registros válidos Entrenamiento (2015-2023): {len(train_df):,}")
print(f"   -> Registros válidos Prueba (2024): {len(test_df):,}")

# ==============================================================================
# 3. ENTRENAMIENTO Y COMPARACIÓN DE MODELOS (+1h, +2h, +3h)
# ==============================================================================
print("\n3. Entrenando modelos predictivos (Random Forest vs HistGradientBoosting vs Ridge)...")

metricas_lista = []
predicciones_2024 = pd.DataFrame({
    'DATE': test_df['DATE'].values,
    'HORA': test_df['HORA'].values,
    'MES': test_df['MES'].values
})

importancias_rf = None

for h in [1, 2, 3]:
    target_col = f'target_t+{h}'
    X_train, y_train = train_df[features], train_df[target_col]
    X_test, y_test = test_df[features], test_df[target_col]
    
    # Modelo Principal: Random Forest Regressor
    rf = RandomForestRegressor(
        n_estimators=150,
        max_depth=16,
        min_samples_leaf=8,
        random_state=42,
        n_jobs=-1
    )
    rf.fit(X_train, y_train)
    pred_rf = rf.predict(X_test)
    
    if h == 1:
        importancias_rf = pd.Series(rf.feature_importances_, index=features).sort_values(ascending=False)
    
    # Modelo Alternativo 1: HistGradientBoostingRegressor
    hgb = HistGradientBoostingRegressor(max_iter=200, max_depth=8, learning_rate=0.05, random_state=42)
    hgb.fit(X_train, y_train)
    pred_hgb = hgb.predict(X_test)
    
    # Modelo Alternativo 2 (Lineal base): Regresión Ridge
    ridge = make_pipeline(StandardScaler(), Ridge(alpha=10.0))
    ridge.fit(X_train, y_train)
    pred_ridge = ridge.predict(X_test)
    
    # Guardar predicciones en DataFrame
    predicciones_2024[f'Obs_t+{h}'] = y_test.values
    predicciones_2024[f'Pred_RF_t+{h}'] = pred_rf
    predicciones_2024[f'Error_RF_t+{h}'] = pred_rf - y_test.values  # Positivo = sobreestimación, Negativo = subestimación
    
    # Calcular métricas obligatorias (MAE, RMSE, R2)
    for nombre_mod, y_pred in [('Random Forest', pred_rf), ('HistGradientBoosting', pred_hgb), ('Regresión Ridge', pred_ridge)]:
        metricas_lista.append({
            'Modelo': nombre_mod,
            'Horizonte': f'+{h} hora{"s" if h > 1 else ""}',
            'MAE (µg/m³)': round(mean_absolute_error(y_test, y_pred), 2),
            'RMSE (µg/m³)': round(root_mean_squared_error(y_test, y_pred), 2),
            'R²': round(r2_score(y_test, y_pred), 4)
        })

df_metricas = pd.DataFrame(metricas_lista)

print("\n=== TABLA OBLIGATORIA DE EVALUACIÓN (CONJUNTO DE PRUEBA 2024) ===")
print(df_metricas[df_metricas['Modelo'] == 'Random Forest'].to_string(index=False))

print("\n=== COMPARATIVA CONTRA MODELOS ALTERNATIVOS ===")
print(df_metricas.pivot(index='Horizonte', columns='Modelo', values=['MAE (µg/m³)', 'RMSE (µg/m³)', 'R²']))

# ==============================================================================
# 4. GENERACIÓN DE GRÁFICAS PARA EL PUNTO 2.4 (Y APOYO AL 2.3)
# ==============================================================================
os.makedirs('resultados_modelo_sp3', exist_ok=True)

# --- GRÁFICA 1: Serie Temporal Observado vs Predicho (+1h, +2h, +3h) en semana crítica de Enero 2024 ---
# Buscamos un periodo continuo de alta contaminación en enero 2024 (picos invernales)
muestra_ene = predicciones_2024[(predicciones_2024['DATE'] >= '2024-01-15') & 
                                (predicciones_2024['DATE'] <= '2024-01-22')]

fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
for idx, h in enumerate([1, 2, 3]):
    ax = axes[idx]
    ax.plot(muestra_ene['DATE'], muestra_ene[f'Obs_t+{h}'], label='Observado (SIMAJ)', color='#1f77b4', lw=2)
    ax.plot(muestra_ene['DATE'], muestra_ene[f'Pred_RF_t+{h}'], label=f'Predicho Random Forest (+{h}h)', color='#ff7f0e', linestyle='--', lw=1.8)
    ax.set_ylabel('PM10 (µg/m³)')
    ax.set_title(f'Horizonte +{h} hora{"s" if h>1 else ""}: Observado vs. Predicho (Episodio Crítico Enero 2024)', fontweight='bold')
    ax.legend(loc='upper right')

plt.xlabel('Fecha y Hora')
plt.tight_layout()
plt.savefig('resultados_modelo_sp3/1_Serie_Observado_vs_Predicho_2024.png')
plt.close()

# --- GRÁFICA 2: Dispersión (Scatter) Observado vs Predicho (+1h, +2h, +3h) ---
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
for idx, h in enumerate([1, 2, 3]):
    ax = axes[idx]
    obs = predicciones_2024[f'Obs_t+{h}']
    pred = predicciones_2024[f'Pred_RF_t+{h}']
    r2_val = r2_score(obs, pred)
    mae_val = mean_absolute_error(obs, pred)
    
    ax.scatter(obs, pred, alpha=0.25, s=12, color='#2ca02c')
    lim_max = max(obs.max(), pred.max())
    ax.plot([0, lim_max], [0, lim_max], 'r--', lw=1.5, label='Identidad (Predicción perfecta)')
    ax.set_title(f'Horizonte +{h}h\nR² = {r2_val:.3f} | MAE = {mae_val:.1f} µg/m³', fontweight='bold')
    ax.set_xlabel('PM10 Observado (µg/m³)')
    if idx == 0:
        ax.set_ylabel('PM10 Predicho (µg/m³)')
    ax.legend(loc='upper left')

plt.tight_layout()
plt.savefig('resultados_modelo_sp3/2_Dispersion_Observado_vs_Predicho.png')
plt.close()

# --- GRÁFICA 3: Comportamiento del Error (Residuales: Sobreestimación vs Subestimación) ---
fig, axes = plt.subplots(1, 2, figsize=(15, 5.5))

# Panel A: Distribución de residuales por horizonte
err_melt = pd.DataFrame({
    '+1 hora': predicciones_2024['Error_RF_t+1'],
    '+2 horas': predicciones_2024['Error_RF_t+2'],
    '+3 horas': predicciones_2024['Error_RF_t+3']
}).melt(var_name='Horizonte', value_name='Error (Predicho - Observado)')

sns.boxplot(data=err_melt, x='Horizonte', y='Error (Predicho - Observado)', ax=axes[0], palette='Set2', showfliers=False)
axes[0].axhline(0, color='red', linestyle='--', lw=1.5)
axes[0].set_title('Distribución del Error por Horizonte\n(>0 Sobreestimación | <0 Subestimación)', fontweight='bold')
axes[0].set_ylabel('Error (µg/m³)')

# Panel B: Error vs Magnitud de concentración real (dificultad ante picos bruscos)
axes[1].scatter(predicciones_2024['Obs_t+1'], predicciones_2024['Error_RF_t+1'], alpha=0.2, s=12, label='+1h', color='#1f77b4')
axes[1].scatter(predicciones_2024['Obs_t+3'], predicciones_2024['Error_RF_t+3'], alpha=0.2, s=12, label='+3h', color='#d62728')
axes[1].axhline(0, color='black', linestyle='--', lw=1.5)
axes[1].set_title('Comportamiento del Error ante Picos de Concentración', fontweight='bold')
axes[1].set_xlabel('Concentración Real Observada PM10 (µg/m³)')
axes[1].set_ylabel('Residual (Predicho - Observado) (µg/m³)')
axes[1].legend()

plt.tight_layout()
plt.savefig('resultados_modelo_sp3/3_Analisis_Error_Residuales.png')
plt.close()

# --- GRÁFICA 4: Importancia de Variables (Justificación técnica sección 2.3) ---
plt.figure(figsize=(10, 6))
importancias_rf.head(12).sort_values().plot(kind='barh', color='#3b75af')
plt.title('Top 12 Variables Más Influyentes en el Modelo Random Forest (+1h)', fontweight='bold')
plt.xlabel('Importancia Relativa (Reducción de Impureza)')
plt.tight_layout()
plt.savefig('resultados_modelo_sp3/4_Importancia_Variables_RF.png')
plt.close()

# Exportar resultados a Excel para el Dashboard y el reporte
with pd.ExcelWriter('resultados_modelo_sp3/Resultados_Prediccion_PM10_LasPintas.xlsx', engine='openpyxl') as writer:
    df_metricas.to_excel(writer, sheet_name='Metricas_Evaluacion', index=False)
    predicciones_2024.to_excel(writer, sheet_name='Predicciones_2024', index=False)
    importancias_rf.reset_index().rename(columns={'index': 'Variable', 0: 'Importancia'}).to_excel(writer, sheet_name='Importancia_Variables', index=False)

print("\n¡Listo! Se guardaron las 4 gráficas y el Excel de métricas en 'resultados_modelo_sp3/'.")