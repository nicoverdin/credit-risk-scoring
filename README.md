# 🏦 Credit Risk Assistant

![Python](https://img.shields.io/badge/Python-3.11-blue?logo=python&logoColor=white)
![Docker](https://img.shields.io/badge/Docker-Compose-2496ED?logo=docker&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)

Un agente de IA conversacional diseñado para la evaluación de riesgos crediticios. Este proyecto integra modelos de lenguaje locales (**Llama 3.1**) a través de Ollama con un backend predictivo basado en **XGBoost**, permitiendo un análisis de riesgo riguroso mediante *tool-calling* estricto.

---

## 🧠 ¿Qué hace este proyecto?

El sistema actúa como un analista de riesgos interactivo. A diferencia de un LLM estándar, este agente está programado para **no alucinar datos**. Valida los inputs del usuario, solicita la información faltante (edad, ingresos, importe del préstamo, score crediticio y años de empleo) y, solo cuando tiene el contexto completo, invoca una API externa para calcular la probabilidad de impago real.

## 📸 Casos de Uso y Demostración

### 1. Validación Estricta de Datos
El agente detecta cuándo la información está incompleta y solicita los campos necesarios antes de realizar cualquier predicción, evitando alucinaciones.

![Validación de Datos](assets/imagen.png)

### 2. Aprobación de Préstamo (Tool-Calling Exitoso)
Una vez recopilados los datos, el agente invoca el motor predictivo y devuelve un veredicto estructurado con la probabilidad de impago.

![Aprobación](assets/imagen_2.png)

### 3. Rechazo Justificado por Alto Riesgo
El sistema es capaz de comunicar decisiones negativas (ej. 86.54% de probabilidad de impago) basándose puramente en los datos del modelo XGBoost.

![Rechazo](assets/imagen_3.png)

---

## 🏗️ Arquitectura del Sistema

El proyecto sigue una arquitectura de microservicios contenerizada:

*   **Frontend (Streamlit):** Interfaz conversacional y gestión del estado de la sesión.
*   **Orquestador AI (Ollama):** Ejecución local de Llama 3.1 con capacidades de invocación de funciones (*Function Calling*).
*   **Motor Predictivo (FastAPI + XGBoost):** API REST que expone el modelo de Machine Learning pre-entrenado para la toma de decisiones.

## ⚔️ Desafíos Técnicos Resueltos

*   **Integración de Tool-Calling Seguro:** Ajuste profundo del *System Prompt* y validación de JSON defensiva para asegurar que el modelo Llama 3.1 ejecute la llamada al backend XGBoost únicamente con tipos de datos correctos, bloqueando la inferencia de variables no proporcionadas por el usuario.
*   **Orquestación y Redes en Docker:** Resolución de conflictos de red en un entorno aislado (`127.0.0.1` vs nombres de servicio en Docker) para lograr una comunicación fluida y bidireccional entre el agente de Streamlit y las APIs de FastAPI y Ollama.
*   **Gestión Eficiente de Recursos (Linux):** Implementación de límites de logging (`json-file`, rotación de logs) y montajes de volúmenes externos para evitar el colapso del disco de la máquina host provocado por las capas pesadas de las imágenes de IA locales.

---

## 🚀 Despliegue en Local

### Requisitos Previos
*   Docker y Docker Compose instalados.
*   Al menos 8GB de RAM disponibles y espacio en disco suficiente para el modelo Llama 3.1.

### Instrucciones

1. Clona el repositorio:
```bash
git clone [https://github.com/tu-usuario/credit-risk-scoring.git](https://github.com/tu-usuario/credit-risk-scoring.git)
cd credit-risk-scoring
```

2. Levanta la infraestructura con Docker Compose:
```bash
docker-compose up -d
```

3. (Solo la primera vez) Descarga el modelo dentro del volumen de Ollama:
```bash
docker exec -it credit-risk-scoring-ollama-1 ollama run llama3.1
```
*(Escribe `/bye` cuando termine la descarga).*

4. Abre tu navegador y accede a la interfaz web:
```text
http://localhost:8501
```