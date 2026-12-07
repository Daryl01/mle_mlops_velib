# Fixtures de test

| Dossier | Nature | Usage |
|---|---|---|
| `real/` | **Extraits réduits de réponses RÉELLES** de l'API Vélib' Métropole, récupérées le 03/12/2026 à 11:19 UTC. Chaque fichier porte un champ `_fixture`, la date de récupération et la règle de sélection des stations. | Vérifier que le parseur accepte le format réel. |
| `synthetic/` + `tests/conftest.py` | **Données SYNTHÉTIQUES** fabriquées pour les tests (pannes, JSON invalide, valeurs aberrantes). | Tester les cas d'erreur. Ne jamais les utiliser comme données d'analyse. |

Aucune de ces fixtures ne sert à mesurer une performance de modèle.
