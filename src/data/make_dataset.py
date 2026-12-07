"""Point d'entrée de la collecte des données Vélib' (gabarit du projet : src/data/make_dataset.py).

Exemples, depuis la racine du dépôt :
    python -m src.data.make_dataset --once              # un relevé pour vérifier
    python -m src.data.make_dataset --duration-s 1800   # 30 minutes
    python -m src.data.make_dataset                     # en continu, Ctrl+C pour arrêter
"""

from src.data.collector import main

if __name__ == "__main__":
    raise SystemExit(main())
