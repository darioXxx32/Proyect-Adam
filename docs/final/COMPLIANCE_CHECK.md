# Verificación de la consigna — Project Presentation II

Esta revisión contrasta la consigna suministrada con el código, los resultados y los documentos finales. La verificación local no equivale a haber expuesto, grabado, subido a Overleaf o entregado en Moodle.

Repositorio final indicado por el estudiante: **https://github.com/darioXxx32/Proyect-Adam**.

## Matriz de cumplimiento

| Requisito | Evidencia | Estado verificable |
|---|---|---|
| Informe de 12–15 páginas | `report_final.pdf`, 15 páginas | Cumple localmente; conteo con pdfinfo |
| Formato IEEE Conference | `\\documentclass[conference]{IEEEtran}`, dos columnas, 10 pt, carta, márgenes originales | Cumple la configuración local; no se cambian márgenes para alcanzar el número de páginas |
| Extendido y corregido desde Presentación I | Sección XII-C; nuevas alternativas, veinte inicios, búsqueda común, ruido, condicionamiento y correcciones de métricas | Cumple; los resultados nuevos se distinguen de los históricos |
| Comentarios del profesor sobre la primera entrega | No se proporcionaron comentarios específicos | No comprobable; no se inventa una retroalimentación recibida |
| Presentación oral de 10 minutos | 14 diapositivas principales y plan de 600 segundos | Material preparado; duración real requiere ensayo/exposición |
| Preguntas de 5 minutos | 19 diapositivas de apoyo y notas en inglés | Material preparado; sesión real pendiente |
| Grabación de 10 minutos | Solo existe una carpeta enlazada; no hay URL directa de una grabación final | Pendiente según la consigna; el usuario confirma que expondrá en clase |
| Implementación C++ | `src/final/`, C++17 y biblioteca estándar | Cumple; construcción limpia y pruebas nativas |
| Definición formal de Adam | Informe II; diapositivas 2–7 | Cumple: variables, gradiente, momentos, corrección y actualización |
| Detalles de implementación | Informe V; diapositiva 8 | Cumple: arquitectura, estado, contador, epsilon, validación y fallos |
| Ejemplos de problemas y datos si aplica | Informe VI; diapositivas 2, 9 y anexos | Cumple: funciones analíticas con solución conocida; aplicaciones de regresión descritas sin atribuir resultados de redes |
| Paradigma de diseño | Informe III-A; diapositiva 8 | Cumple: iterativo, primer orden, escalado diagonal adaptativo |
| Mejor, promedio y peor: tiempo | Informe IV; diapositiva 8 y anexo de coste total | Cumple: Theta(d) por paso denso; coste total separado del número de pasos y coste del gradiente |
| Mejor, promedio y peor: espacio | Informe IV y tabla I; diapositiva 8 y anexos | Cumple: Theta(d); estado mínimo y cuatro buffers reales diferenciados |
| Análisis empírico | Informe VII–XI; diapositivas 9–13 y anexos | Cumple: cinco métodos, siete tasas, cuatro inicios de ajuste y veinte de evaluación |
| Resultados ampliados | 1,985 corridas; 175 lotes de tiempo; regularización y secuencia periódica adicionales | Cumple; comprobación independiente en C++ |
| ¿Se puede mejorar? | Informe X; diapositiva 12 | Evaluado: mejora de mediana del coseno, pero deterioro fuerte de media y máximos; no se afirma mejora robusta |
| Anexo: enlace de Overleaf | Informe, anexo B | Enlace presente; acceso/actualización del proyecto privado no verificados |
| Anexo: enlace de GitHub | Informe, anexo B; diapositiva de recursos | Actualizado a Proyect-Adam; publicación comprobada por separado al terminar |
| Anexo: enlace a la grabación | Retirado del informe a solicitud del estudiante para su presentación en clase | No se proporcionó URL directa de una grabación final |
| PDF del informe y diapositivas para Moodle | `report_final.pdf`, `documentacion/presentacion_10min.pdf` | Archivos listos; no se realizó subida a Moodle |
| Fecha límite según calendario de clase | Calendario no incluido en el proyecto | Debe confirmarse; no se inventa una fecha |

## Comprobaciones técnicas

- Construcción limpia C++17 Release con GCC 13.2.0 y advertencias tratadas como error.
- CTest: pruebas de optimizadores/gradientes/estadística y verificación de resultados.
- Verificador nativo: cantidades de corridas, métricas, presupuestos, selección de tasas, trazas, recurrencia periódica, AdamW y pares del calendario.
- PDF del informe: 15 páginas; sin referencias indefinidas ni cajas que excedan el ancho.
- Presentación: inglés, Adam como eje; 14 páginas principales y 33 con anexos; 33 páginas de notas.
- Estadística y las siete figuras vectoriales: C++17; ningún análisis requiere Python.
- ZIP de Overleaf del informe: fuente, IEEEtran, figuras, tablas e instrucciones; compilación aislada comprobada.
- ZIP de presentación: entrada principal, dos módulos de contenido, envoltorios y recursos locales; compilación aislada comprobada.
- Repositorio de publicación aislado del repositorio general de la materia; sin archivos de otros deberes ni borrados ajenos.

## Qué todavía no se puede marcar como entregado

El material cubre los requisitos técnicos y de contenido. La exposición real, una grabación final si se mantiene ese requisito de la consigna, la subida a Overleaf y Moodle y la fecha oficial no se certifican mediante estos archivos. No hay comentarios concretos del profesor para contrastar su resolución.

Los datos de validación detallados están en `validation.json`, `documentacion/validacion.json` y `results/cpp/verification.json`. Los resultados temporales son los del experimento guardado; no se reejecutó el cronometraje para fabricar una coincidencia con la narración.
