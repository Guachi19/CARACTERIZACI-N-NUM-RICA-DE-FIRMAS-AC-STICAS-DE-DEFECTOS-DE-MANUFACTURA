# CIMM 2027 — etapa 1: geometrías y mapas de propiedades

Este proyecto genera un conjunto sintético reproducible de geometrías idealizadas de discontinuidades y mapas de propiedades elásticas para una probeta bidimensional de aluminio. No simula la formación física de defectos ni calcula respuestas acústicas.

## Modelo y unidades

El dominio tiene ancho de 60 mm y profundidad de 40 mm, discretizado con `dx = dz = 0.1 mm`. Los cálculos y coordenadas se almacenan en SI (m, kg, s, Pa); la configuración geométrica se expresa en mm y las figuras también usan mm. Los arreglos tienen forma `(nz, nx) = (400, 600)` y orden `(z, x)`. Las coordenadas de cada muestra son centros de celda:

`x[i] = (i + 1/2) dx`, `z[j] = (j + 1/2) dz`.

Para aluminio isotrópico, con `rho = 2700 kg/m³`, `E = 69 GPa` y `nu = 0.33`, se calculan:

`lambda = E nu / ((1 + nu)(1 - 2 nu))`

`mu = E / (2(1 + nu))`

`cp = sqrt((lambda + 2 mu) / rho)`, `cs = sqrt(mu / rho)`.

La orientación rectangular se mide desde +x hacia +z (profundidad positiva). El poro es circular y la grieta/delaminación son rectángulos delgados de longitud y apertura configurables. La máscara `ground_truth` vale 1 dentro de la idealización y 0 en el sólido.

Los mapas de `rho`, `E`, `lambda`, `mu`, `cp` y `cs` describen solo el aluminio sólido; los píxeles de discontinuidad se marcan como `NaN`. La máscara se conserva de forma independiente. Estos mapas con NaN no deben conectarse directamente a un solver. En etapa 5 el solver usa constantes del sólido y una máscara escalonada de tracción libre; nunca sustituye las propiedades NaN por parámetros de aire.

## Geometrías predeterminadas

- `D00`: material homogéneo.
- `D01`: poro de diámetro 6 mm, centro `(30, 20) mm`.
- `D02`: grieta rectangular de longitud 10 mm y apertura 0.5 mm, centro `(30, 20) mm`, orientación 45°.
- `D03`: delaminación horizontal de longitud 15 mm y apertura 0.5 mm, centro `(30, 20) mm`.

Los parámetros se editan en `config.yaml`. Cada discontinuidad se valida para permanecer dentro del dominio.

## Instalación y ejecución

Se requiere Python 3.11 o 3.12. Instala las dependencias definidas en `requirements.txt` y ejecuta:

```powershell
python main.py --stage 1 --config config.yaml
```

Pruebas:

```powershell
python -m pytest
```

## Archivos generados

- `dataset/ground_truth/<ID>_mask.npz`: máscara binaria, además de coordenadas `x_m` y `z_m`.
- `dataset/material_maps/<ID>_maps.npz`: seis campos de propiedades sólidas y coordenadas SI.
- `dataset/metadata.csv`: identificador, parámetros geométricos, propiedades del material y rutas relativas.
- `dataset/config_used.yaml`: copia exacta de la configuración utilizada.
- `results/figures/geometry_comparison.{png,svg}`: comparación de las máscaras.
- `results/figures/<ID>_material_maps.{png,svg}`: seis mapas con barras de color y defectos indicados como cavidades.

Los PNG se exportan a 300 dpi. Los mapas equivalentes comparten los mismos límites de color para todas las probetas. No se generan señales, reconstrucciones, FMC/TFM ni resultados acústicos en esta etapa.

## Limitaciones

Las formas son geometrías sintéticas parametrizadas y discretizadas en centros de celda. La representación rectangular de grietas/delaminaciones no incluye contacto, rugosidad, orientación cristalográfica ni una ley de interfaz. No se modelan medios fluidos, condiciones de frontera, propagación elástica o dispersión. Los mapas NaN son únicamente para almacenamiento/visualización; un solver requiere una formulación de interfaz apropiada que se implementará después.

## Etapa 2 — solver elastodinámico FDTD (solo D00)

La implementación añade un solver de primer orden en velocidades y esfuerzos para deformación plana, diferencias espaciales escalonadas de segundo orden y avance temporal leapfrog. Utiliza NumPy y kernels `numba.njit`; no depende de CUDA.

### Malla escalonada y actualización

Sea `nx = 600`, `nz = 400`. En las coordenadas SI del dominio:

- `sxx`, `szz` se ubican en centros de celda `(x[i+1/2], z[j+1/2])`, forma `(nz, nx)`, en tiempos enteros `n*dt`.
- `vx` se ubica en caras verticales `(x[i], z[j+1/2])`, forma `(nz, nx+1)`, en tiempos `(n+1/2)*dt`.
- `vz` se ubica en caras horizontales `(x[i+1/2], z[j])`, forma `(nz+1, nx)`, en tiempos `(n+1/2)*dt`.
- `sxz` se ubica en nodos `(x[i], z[j])`, forma `(nz+1, nx+1)`, en tiempos enteros `n*dt`.

En cada paso primero se actualizan las velocidades desde los esfuerzos del instante entero y después los esfuerzos desde las velocidades del medio paso. Las derivadas usan diferencias centradas entre ubicaciones escalonadas. Para D00 las propiedades son constantes, así que su interpolación entre centros, caras y nodos es exacta; no se interpola ningún mapa con NaN.

### Estabilidad y resolución

Se usa `dt_max = 1 / (cp_max sqrt(1/dx² + 1/dz²))`, `dt = CFL * dt_max` y `nt = ceil(T/dt)`. La comprobación de longitud de onda usa la onda S y el límite superior configurado del ancho de banda (`f_max = bandwidth_factor * f0`). Este factor es un límite de diseño aproximado para el espectro de Ricker, no un corte espectral duro. Con la configuración inicial (`f0=2 MHz`, factor 2), hay aproximadamente **7.75 celdas por longitud de onda S**; se permite el umbral mínimo preliminar de 6, pero se emite una advertencia al quedar por debajo de las 10 celdas preferidas. Esto no sustituye un estudio de convergencia.

### Fuente, fronteras y límites de soporte

La fuente inicial es un pulso Ricker dimensionless aplicado como **tasa de esfuerzo isotrópico**: en cada paso se suma `dt * amplitude * Ricker(t) * perfil_gaussiano` a `sxx` y `szz`. `amplitude` se expresa en Pa/s, el perfil espacial tiene ancho sigma configurable en mm y su máximo es uno. El valor inicial de `t0` es `1.5/f0`. La fuente se distribuye sobre varias celdas y no es una fuente puntual singular.

`boundaries.mode: absorbing` aplica un sponge cuadrático gradual en los cuatro bordes. Es un absorbente aproximado y **no** una PML perfecta. `boundaries.mode: free` implementa tracción libre en los bordes externos: el esfuerzo cortante se fija a cero en sus nodos de borde y los esfuerzos normales se extienden con signo impar en el cálculo de las aceleraciones de borde. Los esfuerzos normales en centros y los esfuerzos tangenciales no relacionados con la normal no se anulan indiscriminadamente.

La etapa 2 se conserva como diagnóstico D00. Para etapa 5, D01–D03 se incorporan mediante una máscara binaria y coeficientes escalonados: celdas vacías no reciben esfuerzo normal ni actualización de velocidad; los nodos de cortante se desactivan junto a vacío y el gradiente de esfuerzo normal usa reflexión impar en la interfaz para aproximar tracción libre. Este tratamiento superó una prueba preliminar de reflexión en una interfaz plana, pero es una aproximación stair-step a centros de celda, no un método de interfaz subcelda. Las cavidades no son regiones de aire elástico.

### Ejecución y archivos de etapa 2

Primero genera/actualiza los artefactos de etapa 1 y luego ejecuta D00:

```powershell
python main.py --stage 1 --config config.yaml
python main.py --stage 2 --config config.yaml
python main.py --stage 2 --config config.yaml --case D00
```

Los principales resultados de etapa 2 son:

- `results/wavefields/<ID>_wavefields.npz`: campos finales escalonados, magnitud de velocidad en snapshots separados por `snapshot_interval`, instantes e índices de snapshot.
- `dataset/signals/<ID>_receivers.npz`: vector temporal, posiciones efectivas de receptores, trazas `vx`/`vz`, unidades y configuración serializada. Las velocidades en receptores se interpolan a centros de celda.
- `results/validation/<ID>_energy.csv`: energía mecánica integrada por unidad de espesor (J/m), junto con resumen JSON, copia YAML de configuración y estimación de memoria/tiempo.
- `results/figures/<ID>_{excitation,vx,vz,speed,receivers,snapshots,energy}.{png,svg}`. Los snapshots de magnitud comparten límites de color. `solver.generate_animation: true` genera un GIF mediante Pillow/Matplotlib sin FFmpeg.

Los receptores son diagnósticos del solver, no FMC. La estimación preliminar de llegada usa el primer cruce de un umbral relativo al pico de cada traza, no la hora del máximo; no es una medición cuantitativa de velocidad ni reemplaza la convergencia espacial/temporal de la etapa 3. La energía de la formulación 2D se reporta por unidad de espesor fuera del plano. El gráfico logarítmico omite ceros y valores menores que `1e-10` del máximo para evitar que el rango dinámico quede dominado por redondeo; el CSV conserva todas las muestras. El almacenamiento de snapshots es disperso; no se guardan todos los campos de cada paso.

## Etapas 3–5: validación, arreglo lineal y FMC

Ejecuta cada etapa por separado o las etapas científicas juntas:

```powershell
python main.py --stage 3 --config config.yaml
python main.py --stage 4 --config config.yaml
python main.py --stage 5 --config config.yaml
python main.py --stage 3-5 --config config.yaml
```

La etapa 3 usa una referencia D00 en `float64`, compara la velocidad longitudinal teórica con un retardo de primer cruce al 5% entre receptores, verifica CFL/campos finitos y prueba una interfaz plana sólido-vacío. Si el error de velocidad excede 5% o falla la interfaz, el proceso integrado bloquea FMC. La sensibilidad espacial compara dos mallas reducidas; no se presenta como convergencia formal.

La etapa 4 configura 8 elementos (o 16 mediante `transducers.count`), centrados en `x=30 mm`, con paso inicial de `3 mm` y profundidad efectiva `z=1 mm`. En modo de emergencia de 4 elementos se seleccionan cuatro elementos del arreglo configurado; para el arreglo de 8 usado aquí las posiciones son 19.5, 25.5, 34.5 y 40.5 mm, con separaciones no uniformes de 6, 9 y 6 mm. Las posiciones y separaciones efectivas se guardan explícitamente. La coordenada física se mantiene en SI en los archivos HDF5; los mapas/figuras etiquetan mm. Los puntos se validan contra el dominio sólido y la interpolación de receptores escalonados es bilineal. La figura `results/figures/transducer_layout.png` muestra la posición y numeración para las cuatro geometrías.

La etapa 5 realiza activación secuencial y registro simultáneo de `vz`, reiniciando los campos entre disparos. FMC tiene forma `(tx, rx, time)` y se guarda como `float32`; la referencia de consistencia `float32`/`float64` está cubierta en pruebas de solver. No se guardan snapshots durante FMC. Cada disparo se checkpointa bajo `dataset/signals/.checkpoints/` para reanudación; archivos FMC completos se reutilizan solo si coinciden hashes de configuración, geometría, posiciones y tiempo. Un piloto estima costo antes de adquirir: si la proyección supera `acquisition.runtime_budget_seconds`, el arreglo se reduce a cuatro elementos; de otro modo se conserva el tamaño configurado.

Cada `dataset/signals/<ID>_fmc.h5` contiene `fmc_raw`, `fmc_residual` (excepto D00), `time`, `transducer_positions` en m, `ground_truth`, parámetros del solver/material y la configuración serializada. `dataset/features.csv` contiene características por par Tx/Rx; `dataset/metadata.csv` se amplía con rutas y parámetros FMC. Las señales diferenciales se calculan como `FMC_defecto - FMC_D00` sin normalización de trazas. La resta solo es válida con configuración externa, excitación, posiciones, discretización y propiedades iguales, garantizadas por hashes.

Se exportan `ascan_comparison.png`, `residual_signals.png`, `spectral_comparison.png`, `bscan_comparison.png`, `fmc_comparison.png`, `feature_comparison.png` y `geometry_comparison.png` a 300 dpi en `results/figures/`; `velocity_validation.png` se genera en etapa 3. `results/validation/validation.csv/json`, `results/summary.json` y `results/summary.md` documentan la salida. Las características temporales usan el registro completo de 30 µs, sin compuertas/gates arbitrarios; el tiempo de llegada usa el primer cruce del umbral relativo configurado. El resumen informa los valores medidos por la ejecución y no genera datos acústicos inventados.

La característica `signal_energy_m2_s = integral(vz^2 dt)` es una métrica de energía de señal, no la energía mecánica en joules. Los receptores son diagnósticos sintéticos, no adquisición experimental. El sponge no es una PML; interfaces escalonadas tienen error geométrico y pueden alterar la dispersión/reflexión.

## Etapas 6–8: TFM, evaluación cuantitativa y figuras

Ejecuta cada fase posterior a la adquisición, o el flujo completo de postproceso:

```powershell
python main.py --stage 6 --config config.yaml
python main.py --stage 7 --config config.yaml
python main.py --stage 8 --config config.yaml
python main.py --stage 6-8 --config config.yaml
```

Estas etapas **solo leen** los HDF5 FMC y características existentes; no vuelven a ejecutar FDTD/FMC ni cambian los archivos originales. Las cuatro adquisiciones se verifican para confirmar que sus posiciones, velocidades, discretización y vector temporal sean compatibles antes de reconstruir.

### TFM y sincronización

Se implementa TFM P–P de velocidad constante:

`tau(x,z,tx,rx) = (|r-r_tx| + |r-r_rx|)/cp + t_offset`.

Los valores se interpolan linealmente en el vector temporal guardado. `tfm_raw_coherent` conserva el promedio de la suma coherente de las trazas reales; `tfm_raw` es la magnitud de la suma coherente de trazas analíticas. Para defectos, `tfm_residual_coherent` y `tfm_residual` se calculan análogamente a partir de `FMC_defecto - FMC_D00`. Las imágenes `*_db` usan `20 log10(max(I/Iref, epsilon))`, con una referencia de amplitud común en la ROI para todos los casos y modalidades. El intervalo de visualización se configura con `reconstruction.dynamic_range_db`.

El tiempo efectivo se calibra **solo con D00**: para cada par Tx≠Rx se busca el máximo de la envolvente analítica en una ventana alrededor del recorrido P directo, se resta el tiempo geométrico `distancia/cp` y se toma la mediana. Se registra también `t0` configurado y el desfase de muestreo de velocidad de medio paso. No se consulta la ground truth de defectos para sincronizar, formar la imagen ni seleccionar la ROI. El offset representa el retardo efectivo del pulso/cadena y queda guardado en cada reconstrucción junto al detalle de pares usados.

La ROI común inicial es `x=5–55 mm`, `z=5–35 mm`, para excluir márgenes externos y la región inmediata al arreglo; puede editarse en `config.yaml`. Se guardan imágenes de dominio completo además de la máscara ROI. Este recorte es una decisión física/visual previa a la evaluación, no se centra en el defecto.

### Métricas y robustez

`results/validation/reconstruction_metrics.csv` informa coordenadas del máximo TFM, distancia al centroide y al contorno de la ground truth, área y centroide segmentados, dimensiones, orientación PCA cuando es interpretable, IoU, Dice y distancia media simétrica entre contornos. La segmentación usa umbrales relativos configurables por imagen; `threshold_sensitivity.csv` conserva los resultados a −3, −6, −12 y −20 dB. Por ello, las métricas de segmentación no comparan amplitudes absolutas. Si una segmentación está vacía, IoU/Dice quedan indefinidos (N/D), no se reportan como cero. D00 no tiene residual: D00−D00 no se presenta como validación independiente.

`acoustic_metrics.csv` reutiliza `dataset/features.csv` para promediar amplitud, RMS, energía de señal, frecuencias y llegada, además de sumar la energía residual respecto a la energía de control. La integral `∫vz²dt` tiene unidades m²/s y **no** es energía mecánica en joules. La etapa de robustez no vuelve a simular ondas: aplica ruido blanco independiente a las trazas FMC de D01 para SNR nominal de 20 y 10 dB y repite la reconstrucción con `cp` perturbada ±2%; las semillas se fijan en YAML.

### Artefactos de etapas 6–8

- `dataset/reconstructions/D00_tfm.h5` … `D03_tfm.h5`: imágenes firmadas y analíticas raw/residuales, imágenes dB, coordenadas SI, vector temporal, posiciones, `cp/cs`, `dx/dz/dt`, frecuencia, ruta al FMC de origen, ROI, máscara, parámetros y offset temporal. D00 no contiene datasets residuales.
- `results/validation/reconstruction_summary.json`: método, sincronización y referencia de amplitud compartida.
- `results/validation/quantitative_metrics.json`, `reconstruction_metrics.csv`, `threshold_sensitivity.csv`, `acoustic_metrics.csv` y `robustness.csv`.
- `results/figures/paper_main_figure.{png,svg,pdf}` y `paper_abstract_figure.{png,svg,pdf}`, además de comparaciones TFM, localización, segmentación, umbrales, A-scan, residual, espectro, B-scan y matriz FMC. Los PNG se exportan a 300 dpi.
- `results/paper_metrics.csv`, `results/paper_results.json` y `results/paper_results.md`: tabla compacta, resultados y dos párrafos de interpretación científica basados en las métricas ejecutadas.

### Limitaciones de interpretación

La TFM actual es una reconstrucción de tiempos de vuelo P–P con `cp` homogénea: no modela ondas S, conversión modal, anisotropía, pérdidas calibradas, dispersión ni trayectorias múltiples. El arreglo disponible contiene cuatro elementos y apertura limitada. Las imágenes residuales requieren un control sano conocido y perfectamente alineado; no representan una inspección independiente sin referencia. Las métricas cuantifican solo estas geometrías idealizadas y no demuestran clasificación ni validez experimental. No se implementan todavía reconstrucción full-wave, clasificación ni etapa 9.
