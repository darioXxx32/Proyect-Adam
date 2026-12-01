# Informe final — Presentación II

El entregable principal es **report_final.pdf**, de **15 páginas**, en inglés como el manuscrito original, con `IEEEtran` en modo `conference`: dos columnas, 10 puntos, papel carta y márgenes originales.

**Todo el análisis numérico, la verificación, las estadísticas, las tablas y las siete figuras vectoriales se implementan en C++17. No se usa Python en la entrega final.**

## Archivos

- `report_final.pdf`: informe final.
- `report_final.tex`: fuente editable.
- `figures/`: siete PDF vectoriales generados directamente por C++.
- `tables/`: siete archivos LaTeX generados por el analizador C++ (siete tablas numeradas en total, junto con las tablas escritas en el manuscrito).
- `overleaf_final.zip`: fuente, clase IEEEtran, figuras, tablas e instrucciones. En Overleaf seleccionar `report_final.tex` y pdfLaTeX.
- `implementation_cpp.zip`: implementación, analizador nativo, pruebas, resultados y fuentes del informe, sin archivos Python.
- `validation.json`: resultado de comprobaciones del PDF, pruebas y lenguaje.
- `LANGUAGE_AUDIT.md`: auditoría que documenta qué se corrigió respecto del flujo anterior.

## Reproducir

Desde la raíz `Adam-Analysis`:

```powershell
cmake -S . -B build-final -G "MinGW Makefiles" -DCMAKE_BUILD_TYPE=Release
cmake --build build-final
.\build-final\AdamAnalysis.exe
.\build-final\analyze_results.exe
ctest --test-dir build-final --output-on-failure
```

`AdamAnalysis` ejecuta optimización, búsqueda y mediciones. `analyze_results` hace verificación independiente, estadística y gráficos PDF. Ambos usan C++17 y su biblioteca estándar. No hace falta instalar bibliotecas de gráficos.

Para compilar y empaquetar el informe sin Python: `powershell -ExecutionPolicy Bypass -File .\build_report.ps1`. LaTeX compone el texto; PowerShell solo orquesta herramientas y crea ZIP.

## Cobertura

Definición formal (II), paradigma (III-A), complejidad de mejor/promedio/peor caso de tiempo y espacio (IV), implementación C++ (V), problemas y datos aplicables (VI), resultados ampliados (VII–XI), modificación evaluada (X), validación (XII), reproducción y enlaces (anexos).

Se verifican 1,985 corridas y 175 lotes de tiempo, además de los puntos de las trazas base, AdamW y la secuencia periódica. La propuesta de tasa coseno mejora la mediana pero empeora media y máximos; el informe reporta esa limitación expresamente.

El repositorio final es https://github.com/darioXxx32/Proyect-Adam. El ZIP de Overleaf está preparado para cargar; no se realizó esa subida ni una grabación nueva. Consulta COMPLIANCE_CHECK.md para distinguir materiales preparados de requisitos externos pendientes.
