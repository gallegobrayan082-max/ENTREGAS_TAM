"""Rutas de la entrega, resueltas desde la ubicación de este archivo.

Nada se resuelve contra el directorio de trabajo: la app se puede lanzar desde
cualquier carpeta y `streamlit run` también cambia de contexto.
"""

from __future__ import annotations

from pathlib import Path

RAIZ = Path(__file__).resolve().parent.parent
"""Carpeta `dashboard_1/`."""

ARTEFACTOS = RAIZ / "artefactos"
"""Modelos entrenados (`.keras`) y el catálogo con sus fichas."""

CATALOGO = ARTEFACTOS / "catalogo.json"


def ruta_modelo(clave: str) -> Path:
    """El archivo `.keras` de una red del catálogo."""
    return ARTEFACTOS / f"{clave}.keras"


def existe_modelo(clave: str) -> bool:
    return ruta_modelo(clave).is_file()
