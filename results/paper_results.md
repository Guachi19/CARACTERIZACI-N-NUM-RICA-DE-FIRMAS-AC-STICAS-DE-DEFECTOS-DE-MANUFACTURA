# Resultados preliminares de TFM y evaluación cuantitativa

## A. Adquisición y procedencia

Se procesaron los FMC HDF5 existentes de D00–D03. No se volvió a ejecutar FDTD ni FMC, y los archivos originales de señales no se modificaron.

## B. Calibración temporal y ecuación TFM

Para cada Tx/Rx y píxel `(x,z)`, el retardo P–P es `tau = (|r-r_tx| + |r-r_rx|)/cp + t_offset`. Se interpola linealmente en el tiempo muestreado. `tfm_*_coherent` almacena el promedio de la suma coherente real; `tfm_*` almacena la magnitud de la suma coherente de señales analíticas. Las imágenes dB usan `20 log10(max(I/Iref, epsilon))` con referencia común entre casos.

Offset calibrado D00: **0.900552 µs**, mediana de 12 picos de envolvente analítica menos el tiempo geométrico P–P. La calibración no consulta la ground truth de defectos.

## C. Región de interés y umbrales

ROI física común: x=5–55 mm, z=5–35 mm. Umbral de segmentación primario: -6.0 dB relativo al máximo de cada imagen; sensibilidad adicional: [-3.0, -6.0, -12.0, -20.0] dB. El umbral es por imagen, por lo que las métricas de segmentación no comparan amplitudes absolutas.

## D. Localización

`results/paper_metrics.csv` informa coordenadas del máximo, distancia al centroide y al contorno de ground truth. Para máscaras de segmentación incluye distancia media simétrica entre contornos.

## E. Segmentación

Se reportan área, IoU, Dice y dimensiones de la máscara umbralizada. Si la segmentación queda vacía, IoU/Dice se consignan como N/D en vez de asignar cero.

## F. Orientación

Para geometrías alargadas se estima orientación del eje principal mediante PCA; para el poro circular no se interpreta la orientación.

## G. Robustez

La sensibilidad usa solo FMC de D01: ruido blanco independiente por traza con SNR nominal de 20 y 10 dB, y cp perturbada en ±2%. No se ejecutó solver en estas variantes.

## H. Características acústicas

`results/validation/acoustic_metrics.csv` reutiliza `dataset/features.csv`. La energía `integral(vz² dt)` es una medida de energía de señal (m²/s), no energía mecánica en joules. El cociente residual/control es una suma de energías de señal, no una probabilidad ni métrica de clase.

## I. Figuras

- `results/figures/paper_main_figure.png`
- `results/figures/paper_main_figure.svg`
- `results/figures/paper_main_figure.pdf`
- `results/figures/paper_abstract_figure.png`
- `results/figures/paper_abstract_figure.svg`
- `results/figures/paper_abstract_figure.pdf`
- `results/figures/tfm_raw_vs_residual.png`
- `results/figures/tfm_raw_vs_residual.svg`
- `results/figures/tfm_raw_vs_residual.pdf`
- `results/figures/localization_errors.png`
- `results/figures/localization_errors.svg`
- `results/figures/localization_errors.pdf`
- `results/figures/segmentation_comparison.png`
- `results/figures/segmentation_comparison.svg`
- `results/figures/segmentation_comparison.pdf`
- `results/figures/threshold_sensitivity.png`
- `results/figures/threshold_sensitivity.svg`
- `results/figures/threshold_sensitivity.pdf`
- `results/figures/robustness.png`
- `results/figures/robustness.svg`
- `results/figures/robustness.pdf`
- `results/figures/ascan_comparison.png`
- `results/figures/ascan_comparison.svg`
- `results/figures/ascan_comparison.pdf`
- `results/figures/residual_signals.png`
- `results/figures/residual_signals.svg`
- `results/figures/residual_signals.pdf`
- `results/figures/spectral_comparison.png`
- `results/figures/spectral_comparison.svg`
- `results/figures/spectral_comparison.pdf`
- `results/figures/bscan_comparison.png`
- `results/figures/bscan_comparison.svg`
- `results/figures/bscan_comparison.pdf`
- `results/figures/fmc_comparison.png`
- `results/figures/fmc_comparison.svg`
- `results/figures/fmc_comparison.pdf`

## J. Limitaciones

- Las geometrías son idealizaciones sintéticas, con interfaz escalonada.
- La TFM usa un modelo P–P homogéneo de velocidad constante; no incorpora S, conversión modal, anisotropía ni pérdidas calibradas.
- Cuatro posiciones de superficie y su apertura limitada restringen resolución y cobertura.
- Las imágenes residuales dependen de la sustracción respecto a D00, control ideal conocido.
- No hay datos experimentales; las imágenes no prueban capacidad de clasificación.
- No se implementó TFM full-wave, inversión, clasificación ni etapa 9.

## K. Resumen cuantitativo

- Casos FMC procesados: 4.
- Trazas FMC existentes procesadas: 64.
- cP teórica: 6153.395 m/s.
- cP numérica: 6154.324 m/s.
- Error de cP previo: 0.015103%.
- Paso temporal FMC: 8.043930 ns.

## L. Características por caso

| Caso | Pico medio (m/s) | Cambio vs D00 (%) | RMS medio (m/s) | Energía residual/control |
|---|---:|---:|---:|---:|
| D00 | 4.793e-05 | 0 | 3.512e-06 | N/D |
| D01 | 5.407e-05 | 12.81 | 4.128e-06 | 0.03977 |
| D02 | 4.825e-05 | 0.6561 | 3.643e-06 | 0.006656 |
| D03 | 6.785e-05 | 41.56 | 5.357e-06 | 0.2096 |

## M. Interpretación científica preliminar

El conjunto contiene 4 casos sintéticos y 64 trazas FMC (4 × 4 por caso), sin repetir la propagación FDTD ni la adquisición. La validación longitudinal previa informó cP teórica=6153.395 m/s, cP numérica=6154.324 m/s y error=0.015103%. La calibración temporal TFM usa 12 trayectorias directas no diagonales de D00; el offset efectivo estimado es 0.9006 µs. Las métricas acústicas se calcularon con las señales y características guardadas, sin normalización individual de trazas.

Con el umbral primario de -6 dB, el máximo TFM residual de D01 se localizó a 3.65 mm del centroide geométrico; para D03 la distancia fue 0.9513 mm. Sus IoU fueron 0.003155 y 0.04686, respectivamente. Estos valores describen únicamente este modelo sintético y esta apertura de cuatro elementos; no constituyen una clasificación de defectos ni validación experimental. La diferencia residual requiere un control sano perfectamente conocido, mientras que la reconstrucción P–P de velocidad constante no modela conversión modal.
