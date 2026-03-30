import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import butter, filtfilt, find_peaks

def main():
    print("--- Simulación de Procesamiento de Señales Biomédicas ---")
    
    # 1. Simulación de una señal de ECG contaminada
    fs = 250  # Frecuencia de muestreo (Hz)
    t = np.arange(0, 5, 1/fs) # 5 segundos de señal temporizada

    # Simulación rudimentaria de los picos R del ECG
    ecg_limpio = np.zeros_like(t)
    picos_reales = np.arange(int(fs*0.2), len(t), int(fs*0.85)) # ~70 BPM
    ecg_limpio[picos_reales] = 1.0 
    
    # Suavizado para simular la forma del complejo QRS
    b_smooth, a_smooth = butter(2, 10/(fs/2), btype='low')
    ecg_limpio = filtfilt(b_smooth, a_smooth, ecg_limpio) * 20

    # Adición de Ruido Fisiológico y del Entorno:
    # a. Interferencia de la red eléctrica (60 Hz en Colombia)
    ruido_60Hz = 0.5 * np.sin(2 * np.pi * 60 * t)
    
    # b. Deriva de la línea base (baja frecuencia, por respiración ~0.3 Hz)
    deriva_linea_base = 1.5 * np.sin(2 * np.pi * 0.3 * t)
    
    # c. Ruido térmico o artefactos de movimiento (ruido blanco)
    ruido_random = 0.2 * np.random.randn(len(t))

    # Señal final que verías en un osciloscopio o monitor ruidoso
    ecg_ruidoso = ecg_limpio + ruido_60Hz + deriva_linea_base + ruido_random

    # 2. SOLUCIÓN: Filtrado Digital de la Señal
    # Diseño de un filtro Butterworth Pasa-Banda (0.5 Hz a 40 Hz)
    # - 0.5 Hz: Elimina la deriva de la línea base (respiración)
    # - 40 Hz: Elimina el ruido de alta frecuencia (incluyendo atenuación del 60 Hz)
    lowcut = 0.5   
    highcut = 40.0 
    nyquist = 0.5 * fs # Teorema de Nyquist
    low = lowcut / nyquist
    high = highcut / nyquist

    # Creamos el filtro de orden 4
    b, a = butter(4, [low, high], btype='band')

    # Aplicamos el filtro usando 'filtfilt' (cero desfase de fase)
    ecg_filtrado = filtfilt(b, a, ecg_ruidoso)

    # 3. EXTRACCIÓN DE CARACTERÍSTICAS: Detección de Frecuencia Cardíaca
    # Buscamos los picos que superen un umbral (altura) con una distancia mínima (0.6s max ~100BPM)
    peaks, _ = find_peaks(ecg_filtrado, height=np.max(ecg_filtrado)*0.5, distance=fs*0.6)
    
    # Calculamos los latidos por minuto (BPM)
    if len(peaks) > 1:
        rr_intervals = np.diff(peaks) / fs # Intervalos en segundos entre picos
        heart_rate = 60 / np.mean(rr_intervals)
        print(f"Frecuencia cardíaca calculada: {heart_rate:.1f} BPM")
    else:
        heart_rate = 0
        print("No se encontraron latidos suficientes para calcular la frecuencia.")

    # 4. VISUALIZACIÓN DE LOS RESULTADOS
    plt.figure(figsize=(10, 8))

    # Gráfica 1: Señal Cruda (Ruidosa)
    plt.subplot(3, 1, 1)
    plt.title("Problema: Señal de ECG Adquirida con Superficie (con Ruido)")
    plt.plot(t, ecg_ruidoso, color='lightcoral', label='ECG Crudo')
    plt.ylabel("Amplitud (mV)")
    plt.legend()
    plt.grid(True)

    # Gráfica 2: Señal Filtrada (Solución)
    plt.subplot(3, 1, 2)
    plt.title("Solución: Señal de ECG Filtrada (Palo de banda 0.5Hz - 40Hz)")
    plt.plot(t, ecg_filtrado, color='dodgerblue', label='ECG Filtrado')
    plt.ylabel("Amplitud (mV)")
    plt.legend()
    plt.grid(True)

    # Gráfica 3: Detección de Frecuencia Cardíaca
    plt.subplot(3, 1, 3)
    plt.title(f"Resultado Clínico: Frecuencia Cardíaca detectada ({heart_rate:.1f} BPM)")
    plt.plot(t, ecg_filtrado, color='dodgerblue')
    plt.plot(t[peaks], ecg_filtrado[peaks], "x", color='red', markersize=10, label='Picos R')
    plt.xlabel("Tiempo (s)")
    plt.ylabel("Amplitud (mV)")
    plt.legend()
    plt.grid(True)

    plt.tight_layout()
    plt.show()

if __name__ == '__main__':
    main()
