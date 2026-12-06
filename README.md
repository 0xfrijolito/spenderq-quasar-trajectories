# spenderq quasar trajectories

Repositorio reproducible de análisis astrofísico estructurado según [`SPEC_GUIDE.md`](../SPEC_GUIDE.md).

## Estructura del proyecto

```text
spenderq-quasar-trajectories/
├── config.yaml                 # Hiperparámetros, rutas, hardware (i7 14th + RTX 4060) y paletas
├── SPEC.md                     # Especificación científica, hipótesis y Quality Gates
├── requirements.txt            # Dependencias Python
├── src/                        # Utilidades modulares (carga de config, guardado dual de figuras)
├── notebooks/                  # Pipeline secuencial (01 curación -> 02 modelo -> 03 validación -> 04 MC/baselines)
├── data/                       # raw/ y processed/ (datos pesados ignorados en Git -> Zenodo)
├── docs/papers/                # Índice bibliográfico REFERENCES.md (PDFs locales ignorados en Git)
├── results/
│   ├── figures/composite/      # Figuras multipanel PDF + captions .txt
│   ├── figures/panels/         # Subpaneles individuales PDF para LaTeX
│   ├── tables/                 # Tablas CSV y LaTeX generadas programáticamente
│   └── audit/                  # Reporte adversarial referee_report.md
└── paper/                      # Manuscrito en formato Astronomy & Astrophysics (aa.cls)
```

## Instalación rápida

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
```

## Datos y Reproducibilidad

- **Datos derivados (Zenodo):** *(Pendiente de asignar DOI al finalizar Fase 4)*
- **Autor:** J. M. Ramírez — Universidad de Concepción, Chile.
