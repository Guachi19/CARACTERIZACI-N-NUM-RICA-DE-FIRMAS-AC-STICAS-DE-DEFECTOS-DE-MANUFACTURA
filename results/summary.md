# CIMM 2027 — resumen de etapas 3–5

Resultados generados por simulación numérica; no son datos experimentales.

## Validación

- Velocidad P teórica: 6153.395 m/s
- Velocidad P numérica: 6154.324 m/s
- Error relativo: 0.0151%
- Método de llegada: first crossing of 5% of each receiver's own peak in vz
- Sensibilidad de malla (diferencia entre dos mallas): 1.282%

## FMC

- Casos completados: 4
- Trazas FMC guardadas: 64
- Elementos del arreglo: 4
- Separaciones Tx adyacentes (mm): [6.0000000000000036, 8.999999999999996, 6.0]
- Duración simulada: 30.004 µs (3730 pasos, dt=8.043930 ns)
- Tiempo de etapa FMC (adquisición y exportación): 123.80 s (pared de esta ejecución: 5.85 s)
- Proyección FMC: 274.07 s para 8 elementos; política de presupuesto: reduced to the 4-element emergency array
- Tiempo estacionario por disparo medido: 8.25 s

| Caso | A-scan: media de pico (m/s) | Residual: media de energía/control |
|---|---:|---:|
| D00 | 4.79327e-05 | — |
| D01 | 5.40722e-05 | 8.91739 |
| D02 | 4.82472e-05 | 0.978651 |
| D03 | 6.78532e-05 | 77.6039 |

La integral de `vz² dt` es una **energía de señal** con unidades m²/s; no representa por sí misma energía mecánica en joules.

## Limitaciones

- Las cavidades son geometrías idealizadas de etapa 1, no defectos formados físicamente.
- Las interfaces sólido-vacío se representan sobre una malla escalonada por centros de celda; no hay geometría subcelda.
- El sponge es absorbente aproximado, no una PML.
- Dos resoluciones solo dan sensibilidad preliminar, no convergencia formal.
- Los datos son sintéticos y no están validados experimentalmente.
- No se implementaron FMC de laboratorio, TFM ni clasificación.
