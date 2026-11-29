import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams['figure.dpi'] = 150

# Cargar las predicciones ya calculadas
df_pred = pd.read_excel('resultados_modelo_sp3/Resultados_Prediccion_PM10_LasPintas.xlsx', sheet_name='Predicciones_2024')
df_pred['DATE'] = pd.to_datetime(df_pred['DATE'])

# Filtrar episodio crítico real de Diciembre 2024 (picos de hasta 588 µg/m³)
muestra_dic = df_pred[(df_pred['DATE'] >= '2024-12-14 00:00:00') & 
                      (df_pred['DATE'] <= '2024-12-21 23:00:00')]

fig, axes = plt.subplots(3, 1, figsize=(14, 11), sharex=True)
for idx, h in enumerate([1, 2, 3]):
    ax = axes[idx]
    ax.plot(muestra_dic['DATE'], muestra_dic[f'Obs_t+{h}'], label='Observado (SIMAJ)', color='#1f77b4', lw=2)
    ax.plot(muestra_dic['DATE'], muestra_dic[f'Pred_RF_t+{h}'], label=f'Predicho Random Forest (+{h}h)', color='#ff7f0e', linestyle='--', lw=1.8)
    ax.set_ylabel('PM10 (µg/m³)')
    ax.set_title(f'Horizonte +{h} hora{"s" if h>1 else ""}: Observado vs. Predicho (Episodio Crítico Diciembre 2024)', fontweight='bold')
    ax.legend(loc='upper right')

plt.xlabel('Fecha y Hora')
plt.tight_layout()
plt.savefig('resultados_modelo_sp3/1_Serie_Observado_vs_Predicho_2024.png')
plt.close()
print("¡Gráfica 1 corregida y guardada con éxito!")