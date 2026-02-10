# 🫁 Bronchoflow - Detección de COVID-19 mediante Machine Learning

**Sistema de diagnóstico de enfermedades respiratorias utilizando estimación de densidad kernel no paramétrica de Epanechnikov (EKDE) aplicada a imágenes de rayos X de tórax**

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![Scikit-learn](https://img.shields.io/badge/Scikit--learn-1.0+-orange.svg)](https://scikit-learn.org/)
[![License](https://img.shields.io/badge/License-Educational-green.svg)](LICENSE)

---

## 📋 Tabla de Contenidos

- [Descripción](#-descripción)
- [Características](#-características)
- [Metodología](#-metodología)
- [Dataset](#-dataset)
- [Resultados](#-resultados)
- [Instalación](#-instalación)
- [Uso](#-uso)
- [Publicaciones](#-publicaciones)
- [Tecnologías](#-tecnologías)
- [Autores](#-autores)

---

## 📖 Descripción

**Bronchoflow** es un sistema de diagnóstico asistido por computadora que utiliza técnicas de **Machine Learning no paramétricas** para detectar COVID-19 en imágenes de rayos X de tórax. A diferencia de los métodos tradicionales basados en redes neuronales convolucionales (CNN), este proyecto explora el uso del **kernel de Epanechnikov** para la extracción de características relevantes.

### Objetivo Principal

Determinar si la **estimación de densidad kernel no paramétrica de Epanechnikov (EKDE)** es una herramienta de extracción de características efectiva para un modelo de aprendizaje estadístico en la detección de anomalías en imágenes médicas.

### ¿Por qué EKDE?

- ✅ **Flexibilidad**: Modela distribuciones sin asumir formas específicas
- ✅ **Adaptabilidad**: Se ajusta a variaciones de intensidad de píxeles
- ✅ **Eficiencia computacional**: Menor complejidad que CNNs profundas
- ✅ **Interpretabilidad**: Características estadísticas claras (media y desviación estándar)

---

## ✨ Características

### Técnicas Implementadas

1. **Kernel Density Estimation (KDE)**
   - Kernel de Epanechnikov con forma parabólica
   - Estimación de distribución de intensidades de píxeles
   - Cálculo automático de bandwidth óptimo

2. **Extracción de Características**
   - Media (μ): Intensidad promedio de la distribución
   - Desviación estándar (σ): Variabilidad en la distribución

3. **Clasificador de Regresión Logística Bimodal**
   - Modelo estadístico supervisado
   - Clasificación binaria: COVID-19 vs Normal
   - Validación cruzada 10-fold

### Pipeline Completo

```
Imagen Rayos X → EKDE → [μ, σ] → Regresión Logística → Predicción
```

---

## 🔬 Metodología

### 1. Preprocesamiento de Imágenes

- **Input**: Imágenes de rayos X de tórax (escala de grises)
- **Normalización**: Conversión de intensidades de píxeles a rango [0, 1]
- **Sin augmentation**: Se utilizan las imágenes originales

### 2. Estimación de Densidad Kernel (EKDE)

La función de densidad se estima mediante:

```
f̂(x) = (1/nh) Σ K((x - xᵢ)/h)
```

Donde:
- `n`: Número de muestras (píxeles)
- `h`: Bandwidth (ancho de banda)
- `K(x)`: Kernel de Epanechnikov

**Kernel de Epanechnikov:**

```
K(x) = (3/4)(1 - x²)  si |x| < 1
K(x) = 0              en otro caso
```

**Bandwidth óptimo:**

```
h = 0.9 × n^(-1/5) × min(σ, IQ/1.349)
```

### 3. Extracción de Características

Para cada imagen `z`, se calcula:

```
ϕz = [μ(f̂(z)), σ(f̂(z))]
```

Esto genera un vector de 2 características que alimenta el clasificador.

### 4. Clasificación con Regresión Logística

Modelo bimodal:

```
P(COVID-19|ϕ) = 1 / (1 + exp(-w^T ϕ))
```

Donde `w` son los pesos aprendidos durante el entrenamiento.

---

## 📊 Dataset

### COVID-19 Radiography Database

- **Fuente**: [Kaggle - COVID-19 Radiography Database](https://www.kaggle.com/tawsifurrahman/covid19-radiography-database)
- **Desarrolladores**: 
  - Qatar University, Doha
  - University of Dhaka, Bangladesh
  - Colaboradores de Pakistán y Malasia

### Composición del Dataset

| Clase | Cantidad de Imágenes |
|-------|---------------------|
| **COVID-19** | 3,616 |
| **Normales** | 10,192 |
| **Total usado** | **13,808** |

### División del Dataset

| Subset | Normales | COVID-19 | Total |
|--------|----------|----------|-------|
| **Training (70%)** | 7,171 | 2,494 | 9,665 |
| **Testing (30%)** | 3,021 | 1,122 | 4,143 |

### Características de las Imágenes

- **Formato**: PNG, escala de grises
- **Tipo**: Rayos X de tórax (posteroanterior)
- **Contenido COVID-19**: 
  - Opacidades pulmonares
  - Infiltrados intersticiales
  - Patrones de vidrio esmerilado
  - Consolidación bilateral

---

## 🎯 Resultados

### Métricas de Desempeño

#### Testing Stage (30% del dataset)

| Métrica | Valor | Interpretación |
|---------|-------|----------------|
| **Accuracy** | 70.14% | Clasificaciones correctas totales |
| **Sensitivity (TPR)** | 59.26% | Capacidad de detectar COVID-19 |
| **Specificity (TNR)** | 74.18% | Capacidad de identificar casos normales |
| **F1-Score** | 64.24% | Balance precision-recall |
| **AUC-ROC** | 0.70 | Área bajo la curva ROC |
| **Positive LR** | 2.31 | Razón de verosimilitud positiva |
| **Negative LR** | 0.55 | Razón de verosimilitud negativa |

### Matriz de Confusión (Testing)

```
                Predicción
              Normal  COVID-19
Real  Normal   2,241     780  (74.18% especificidad)
      COVID-19   457     665  (59.26% sensibilidad)
```

### Intervalos de Confianza (95%)

- **Intercepto**: [2.16, 3.58]
- **Media (μ)**: [20.63, 27.93]
- **Desviación (σ)**: [-54.76, -44.99]

### Interpretación Clínica

✅ **Fortalezas:**
- Alta especificidad (74.18%): Excelente en identificar pacientes sanos
- Baja tasa de falsos positivos
- Resultados negativos confiables

⚠️ **Limitaciones:**
- Sensibilidad moderada (59.26%): Puede omitir algunos casos de COVID-19
- 457 falsos negativos en testing
- **Uso recomendado**: Herramienta de screening, NO reemplazo de diagnóstico médico

---

## 🚀 Instalación

### Requisitos del Sistema

- Python 3.8 o superior
- 4GB RAM mínimo
- 2GB espacio en disco

### Dependencias

```bash
pip install numpy pandas scikit-learn matplotlib scipy
```

O usando el archivo `requirements.txt`:

```bash
pip install -r requirements.txt
```

### Contenido de `requirements.txt`

```
numpy>=1.21.0
pandas>=1.3.0
scikit-learn>=1.0.0
matplotlib>=3.4.0
scipy>=1.7.0
opencv-python>=4.5.0
```

---

## 💻 Uso

### 1. Clonar el Repositorio

```bash
git clone https://github.com/verolopezmar/bronchoflow.git
cd bronchoflow
```

### 2. Descargar el Dataset

```bash
# Opción 1: Kaggle CLI
kaggle datasets download -d tawsifurrahman/covid19-radiography-database

# Opción 2: Manual
# Descargar desde: https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database
```

### 3. Ejecutar el Modelo

```python
from bronchoflow import EKDEClassifier

# Inicializar clasificador
clf = EKDEClassifier(kernel='epanechnikov', cv_folds=10)

# Entrenar
clf.fit(X_train, y_train)

# Predecir
predictions = clf.predict(X_test)

# Evaluar
metrics = clf.evaluate(X_test, y_test)
print(f"Accuracy: {metrics['accuracy']:.2%}")
print(f"Sensitivity: {metrics['sensitivity']:.2%}")
print(f"Specificity: {metrics['specificity']:.2%}")
```

### 4. Análisis de una Imagen Individual

```python
from bronchoflow import analyze_xray_image

# Cargar imagen
image_path = 'data/COVID-19/image001.png'

# Obtener predicción
result = analyze_xray_image(image_path, model=clf)

print(f"Predicción: {result['class']}")
print(f"Probabilidad COVID-19: {result['probability']:.2%}")
print(f"Características EKDE: μ={result['mean']:.3f}, σ={result['std']:.3f}")
```

---

## 📄 Publicaciones

### Paper Científico

**Título**: *Epanechnikov Nonparametric Kernel Density Estimation Based Feature-Learning in Respiratory Disease Chest X-Ray Images*

**Autores**:
- Verónica Ana López Marsico (UCA)
- Antonio Quintero-Rincón (UCA)
- Hadj Batatia (Heriot-Watt University, Dubai)

**Publicado en**:
- **Springer Computer Science**
- XIII Jornadas Cloud Computing, Big Data & Emerging Topics (UNLP)

**DOI**: [Pendiente de publicación final]

### Presentación en Conferencia

**Evento**: Jornada Nacional de IA en Diagnóstico por Imágenes  
**Institución**: Universidad Católica Argentina (UCA)  
**Rol**: Autora y expositora  
**Año**: 2024

**Abstract presentado**:
> "Bronchoflow: Nonparametric Kernel Density Estimation Based Feature Learning in Respiratory Disease Chest X-Ray Images"

---

## 🛠️ Tecnologías

### Lenguajes y Frameworks

- **Python 3.8+**: Lenguaje principal
- **NumPy**: Operaciones numéricas y matrices
- **Pandas**: Manipulación de datos
- **Scikit-learn**: Machine Learning (Regresión Logística, métricas)
- **SciPy**: Funciones estadísticas y KDE
- **Matplotlib**: Visualización de resultados
- **OpenCV**: Procesamiento de imágenes

### Algoritmos

- **Epanechnikov Kernel Density Estimation**
- **Bimodal Logistic Regression**
- **10-Fold Cross-Validation**

---

## 👥 Autores

**Verónica Ana López Marsico**
- Estudiante de Licenciatura en Ciencia de Datos
- Universidad Católica Argentina (UCA)
- [LinkedIn](https://www.linkedin.com/in/verolopmar/) • [GitHub](https://github.com/verolopezmar) • [Email](mailto:veronicalopezmar@gmail.com)

**Directores de Investigación:**
- Dr. Antonio Quintero-Rincón (UCA)
- Dr. Hadj Batatia (Heriot-Watt University, Dubai)

---

## 📚 Referencias

1. V. A. Epanechnikov, "Non-parametric estimation of a multivariate probability density," *Theory of Probability & Its Applications*, 1969.
2. M. E. H. Chowdhury et al., "Can AI help in screening viral and COVID-19 pneumonia?" *IEEE Access*, 2020.
3. T. Rahman et al., "Exploring the effect of image enhancement techniques on COVID-19 detection using chest X-ray images," *Computers in Biology and Medicine*, 2021.

---

## 🔮 Trabajo Futuro

### Mejoras Planificadas

- [ ] **Deep Learning Hybrid**: Combinar EKDE con CNN para mejorar sensibilidad
- [ ] **Optimización de Threshold**: Ajustar umbral de decisión para balance sensitivity/specificity
- [ ] **Multi-clase**: Extender a detección de neumonía viral, neumonía bacteriana, tuberculosis
- [ ] **Explicabilidad**: Agregar mapas de calor (Grad-CAM) sobre regiones de interés
- [ ] **Validación Externa**: Probar en datasets de otros hospitales/países
- [ ] **Interfaz Web**: Aplicación para uso clínico con upload de imágenes

---

## 📞 Contacto

Para consultas sobre el proyecto:

- **Issues**: [GitHub Issues](https://github.com/verolopezmar/bronchoflow/issues)
- **Email**: veronicalopezmar@gmail.com
- **LinkedIn**: [linkedin.com/in/verolopmar](https://www.linkedin.com/in/verolopmar/)

---

## ⚖️ Disclaimer Médico

**⚠️ IMPORTANTE**: Este proyecto es una **herramienta de investigación** y **NO debe ser utilizado como sustituto del diagnóstico médico profesional**. 

- Los resultados deben ser **validados por profesionales de la salud**
- La sensibilidad del 59.26% indica que **puede omitir casos reales de COVID-19**
- Diseñado como herramienta de **screening complementaria**, no diagnóstica
- Siempre consulte con personal médico calificado

---

## 📜 Licencia

Este proyecto tiene fines **educativos y de investigación**.

```
Copyright (c) 2024 Verónica Ana López Marsico
Universidad Católica Argentina (UCA)

Permitido su uso para investigación académica y educación.
```

---

**Última actualización**: Febrero 2025  
**Versión**: 1.0  
**Estado**: ✅ Publicado en Springer Computer Science
