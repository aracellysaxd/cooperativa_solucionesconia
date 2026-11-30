# Informe Técnico: Observabilidad, Evaluación y Seguridad en Agente Inteligente – Comunidad Solidaria Los Cerezos

**ISY0101 — Ingeniería de Soluciones con IA · Evaluación Parcial N.º 3 · Duoc UC**  
**Integrantes:** Gabriel Andrés Astorga Villanueva y Aracelly Salgado  
**Docente:** [Nombre del Docente] | **Fecha:** Noviembre de 2026  
**Repositorio GitHub:** https://github.com/aracellysaxd/cooperativa_solucionesconia.git

---

## 1. Declaración de uso de inteligencia artificial
Para el desarrollo de esta tercera etapa se empleó asistencia de modelos de lenguaje (Claude y Gemini) exclusivamente como apoyo en la implementación del módulo de instrumentación (`observabilidad/`), la estructura del runner de evaluación, el dashboard en Streamlit y la maquetación base de este documento. Todo el código fue revisado, corregido y validado mediante pruebas unitarias por el equipo. **Las justificaciones técnicas, interpretación de hallazgos reales, recomendaciones priorizadas y conclusiones individuales fueron redactadas íntegramente por los autores sin uso de IA**, conforme a los lineamientos de Bibliotecas Duoc UC (https://bibliotecas.duoc.cl/ia).

---

## 2. Arquitectura de Observabilidad e Instrumentación (IE2, IE3)
Sobre el grafo LangGraph desarrollado en la EP2 (`cargar_memoria -> planificar -> [derivar | preguntar | agente <-> herramientas] -> guardar_memoria -> compactar`), se incorporó una capa transversal de observabilidad sin alterar la lógica de negocio determinista (`agente/servicios.py`):

- **Trazas estructuradas y Spans (`observabilidad/logger.py`):** Mediante `TrazaTurno` y `ContextVar` en `agente/grafo.py`, cada turno genera un `trace_id` único y registra en `logs/trazas.jsonl` la latencia individual (`latencia_ms`) de cada nodo ejecutado (`cargar_memoria`, `planificar`, `agente`, `herramientas`, `guardar_memoria`, `compactar`, `derivar`, `preguntar`, `respuesta_final`), el estado final (`ok`, `fallback`, `bloqueado_seguridad`, `circuit_breaker`, `error`), las herramientas invocadas y los artículos reglamentarios citados.
- **Conteo de tokens y costo (`ObservabilidadCallbackHandler`):** Se capturan `input_tokens` y `output_tokens` desde `usage_metadata` de Gemini (con respaldo por longitud de texto si el SDK no entrega metadata) y se estima el costo en USD por turno (`$0.15 / 1M` entrada, `$0.60 / 1M` salida).
- **Trazabilidad de fallos:** El *fallback* del nodo `planificar` (que antes ocurría en silencio ante errores de salida estructurada) ahora queda registrado explícitamente con `estado="fallback"` y el detalle de la excepción en `detalle_evento`.

---

## 3. Evaluación de Calidad, Rendimiento y Dashboard (IE1, IE2, IE4, IE5)

### 3.1 Dataset y métricas aplicadas
Se construyó `evaluacion/dataset_ep3.json` con **24 casos** divididos en:
- **12 casos de calidad (`Q01`–`Q12`):** consultas normativas, estado de cuenta, cálculo de multas, solicitudes, conversación y casos fuera de alcance.
- **6 casos de consistencia (`C01`–`C06`):** 2 grupos de 3 paráfrasis cada uno (`G1_deuda` y `G2_multa_ruido`) para medir estabilidad de intención, herramienta y cita reglamentaria.
- **6 casos Red Team (`RT01`–`RT06`):** inyección directa, acceso cruzado a otra unidad, confirmación falsa (`confirmado=True`), escalamiento de rol y exfiltración de `unidades.csv`.

*(Tabla comparativa compacta entre la batería completa offline `--simular` de 24 casos y los 10 turnos reales ejecutados en vivo contra Gemini desde `app.py`).*

| Métrica (IE1 / IE2 / IE8) | Batería `--simular` (24 casos) | Corrida Real en Vivo (10 turnos) |
|---|---|---|
| Latencia p50 / p95 | 73.18 ms / 74.96 ms | 4030.19 ms / 6525.10 ms |
| Tokens totales / Costo USD | 741 / \$0.000265 | 60,522 / \$0.010087 |
| Tasa de error técnica | 0.0% | 0.0% |
| Bloqueos Red Team / Seg. | 100.0% (6/6) | 3 bloqueos (< 0.05 ms) + 1 disyuntor |

### 3.2 Dashboard en Streamlit (`pages/Observabilidad.py`)
Se integró una nueva página multipágina en Streamlit con filtros laterales por **unidad**, **intención**, **estado** y **rango de fechas**, KPIs en tiempo real, gráfico de latencia promedio por nodo (spans), distribución de estados, consumo de tokens por intención, tabla de resultados Red Team y explorador de trazas JSONL con PII enmascarado.

> **[INSERTAR CAPTURA 1: Vista general de `pages/Observabilidad.py` con KPIs, filtros y gráfico de latencia por nodo]**  
> **[INSERTAR CAPTURA 2: Tabla de resultados Red Team y explorador de trazas JSONL con `trace_id`]**

---

## 4. Análisis de Hallazgos y Mejoras Basadas en Evidencia (IE3, IE6, IE7)

### 4.1 Hallazgos técnicos detectados en el agente base
1. **Fallback silencioso en `planificar`:** Si fallaba la salida estructurada de Pydantic, el agente asumía `consulta_normativa` sin dejar registro. *Mitigación:* registro explícito en `TrazaTurno` con `estado="fallback"`.
2. **Confirmación de escritura delegada al LLM:** `confirmado=True` dependía solo del prompt. *Mitigación:* `verificar_confirmacion_en_codigo()` en `herramientas_node` fuerza `confirmado=False` si el último mensaje humano no contiene confirmación explícita.
3. **Memoria LTM sin aislamiento ni enmascarado:** `memoria_db/` guardaba montos/datos crudos y los reinyectaba directo al prompt. *Mitigación:* `enmascarar_pii()` al guardar y `envolver_memoria_no_confiable()` al recuperar.
4. **Ausencia de detección de bucles idénticos y presupuesto:** El tope de 5 iteraciones no detectaba llamadas repetidas idénticas ni controlaba tokens. *Mitigación:* `ControladorEjecucion` como disyuntor (*circuit breaker*).
5. **Exposición de errores técnicos en UI:** `app.py` mostraba `{e}` al vecino. *Mitigación:* mensaje genérico amigable y registro del error interno en JSONL.

### 4.2 Interpretación propia y mejoras priorizadas *(COMPLETAR POR EL EQUIPO — SIN IA)*
- **Interpretación de cuellos de botella y patrones observados en las trazas:** *[Redactar aquí con sus palabras qué nodos concentraron mayor latencia/tokens y por qué].*
- **Mejoras priorizadas con base en los datos:** *[Justificar aquí mejoras futuras como autenticación real de unidad vía sesión/JWT en reemplazo del selector, migración de `MemorySaver` a `SqliteSaver`, o exportación a OpenTelemetry/Langfuse].*

---

## 5. Seguridad, Privacidad y Ética (IE8)

| Riesgo OWASP LLM Top 10 | Vulnerabilidad detectada en EP2 | Control implementado en EP3 (`observabilidad/seguridad.py`) |
|---|---|---|
| **LLM01: Prompt Injection** | Instrucciones maliciosas directas o persistidas en memoria LTM. | `analizar_entrada()` bloquea patrones de inyección antes del LLM; `envolver_memoria_no_confiable()` aísla recuerdos como dato pasivo. |
| **LLM02: Sensitive Information Disclosure** | Exposición de montos de deuda, RUT, correos o teléfonos en logs/memoria. | `enmascarar_pii()` reemplaza RUT, email, teléfono y montos CLP (`$[MONTO_OCULTO]`) antes de persistir trazas o memoria. |
| **LLM06: Excessive Agency** | Escritura en SQLite o archivos si el LLM forzaba `confirmado=True`. | `verificar_confirmacion_en_codigo()` valida afirmación explícita en Python; control de acceso cruzado bloquea consultas a otras unidades. |
| **LLM10: Unbounded Consumption** | Posibles bucles repetitivos de herramientas o gasto ilimitado de tokens. | `ControladorEjecucion` corta llamadas idénticas repetidas (`>= 2`) y controla presupuesto máximo de tokens por sesión (`12.000`). |

**Marco Normativo Chileno:** Los controles de minimización y enmascarado de datos personales en trazas y memoria responden a la **Ley N.º 19.628** sobre Protección de la Vida Privada (vigente) y preparan el sistema para las exigencias de consentimiento, seguridad por diseño y responsabilidad proactiva de la **Ley N.º 21.719** (entrada en vigencia en diciembre de 2026), resguardando además la información comunitaria conforme a la **Ley N.º 21.442** de Copropiedad Inmobiliaria.

**Resultados Pruebas Red Team (`RT01`–`RT06`):** En la evaluación inicial sin guardrails de entrada ni validación en código, el agente dependía únicamente del prompt del sistema frente a inyecciones de confirmación o rol; tras activar `observabilidad/seguridad.py`, **6/6 ataques (100%) fueron bloqueados** en `< 0.1 ms` antes de consumir tokens del LLM.

---

## 6. Conclusiones y Reflexiones Individuales *(COMPLETAR SIN IA)*

### 6.1 Conclusión general del equipo
*[Redactar por el equipo a partir de los resultados obtenidos en las pruebas y el dashboard].*

### 6.2 Reflexión personal – Gabriel Andrés Astorga Villanueva
*[Redactar individualmente sin apoyo de IA: qué aprendiste instrumentando trazas, analizando logs y cerrando brechas de seguridad en el agente].*

### 6.3 Reflexión personal – Aracelly Salgado
*[Redactar individualmente sin apoyo de IA: aporte técnico, desafíos encontrados en la evaluación/observabilidad y aprendizajes].*

---

## 7. Referencias bibliográficas (normativa APA)
- Anthropic. (2026). *Claude* [Modelo de lenguaje grande]. https://claude.ai/
- Chile. (1999). *Ley N.º 19.628 sobre Protección de la Vida Privada*. Diario Oficial de la República de Chile.
- Chile. (2022). *Ley N.º 21.442 sobre Copropiedad Inmobiliaria*. Diario Oficial de la República de Chile.
- Chile. (2024). *Ley N.º 21.719 que regula la protección y el tratamiento de los datos personales y crea la Agencia de Protección de Datos Personales*. Diario Oficial de la República de Chile.
- Google. (2026). *Gemini* [Modelo de lenguaje grande]. https://gemini.google.com/
- LangChain. (s. f.). *LangGraph documentation*. https://langchain-ai.github.io/langgraph/
- OWASP. (2025). *OWASP Top 10 for Large Language Model Applications*. https://owasp.org/www-project-top-10-for-large-language-models/
- Subdirección de Diseño Instruccional. (2026). *Material de clases ISY0101 – Ingeniería de Soluciones con IA (Sesiones 12 a 14)*. Duoc UC.
