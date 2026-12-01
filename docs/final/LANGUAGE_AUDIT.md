# Auditoría de lenguaje — entrega final corregida

La versión anterior usaba C++17 para optimizadores, funciones, ajuste de tasas, ruido y cronometraje, pero usaba Python para verificar resultados, calcular estadísticas y generar gráficos. Por tanto, no cumplía una prohibición de Python para todo el análisis.

Se corrigió el flujo completo. La entrega vigente usa C++17, conforme al lenguaje exigido por la consigna de Presentación II:

| Parte | Lenguaje / herramienta vigente |
|---|---|
| Adam, Momentum, AMSGrad, AdaGrad, RMSProp, variantes | C++17: `src/final/optimizer.cpp` |
| Funciones y gradientes | C++17: `src/final/objectives.cpp` |
| Experimentos, ajuste, ruido y cronometraje | C++17: `src/final/main.cpp` |
| Mediana, media, cuartiles, IQR y comparaciones pareadas | C++17: `src/final/statistics.hpp` y `analysis.cpp` |
| Verificación de datos, recurrencias y criterios de éxito | C++17: `src/final/analysis.cpp` |
| Gráficos PDF vectoriales | C++17: `src/final/figure.cpp` |
| Pruebas | C++17 y CTest |
| Composición del manuscrito | LaTeX / pdfLaTeX |
| Ejecución de herramientas y creación de ZIP | PowerShell / .NET; no calcula estadísticas |

## Reproducción del análisis sin intérpretes

Desde `Adam-Analysis`:

```powershell
cmake -S . -B build-final -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build-final
.\build-final\AdamAnalysis.exe
.\build-final\analyze_results.exe
ctest --test-dir build-final --output-on-failure
```

El primer ejecutable genera los experimentos. El segundo verifica los resultados y calcula todas las estadísticas, tablas y gráficos. La opción `--verify-only` verifica sin regenerar archivos.

Para construir el PDF y los paquetes: `powershell -ExecutionPolicy Bypass -File .\build_report.ps1`.

Los dos ZIP finales contienen cero archivos `.py`, `.pyc` o `.pyw`. Los scripts históricos del proyecto original no forman parte de la entrega ni son dependencias del flujo vigente. Los tres scripts de análisis/empaquetado introducidos durante la ampliación fueron sustituidos y eliminados del flujo activo.

La corrección no cambia los resultados experimentales ya obtenidos en C++; recalcula y verifica sus estadísticas con código nativo y reemplaza las siete figuras por PDF generados directamente en C++.
