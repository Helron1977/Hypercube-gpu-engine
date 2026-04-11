# MISSION QA : STABILISATION SÉMANTIQUE 4-PIPE

**STATUT** : PRIORITAIRE
**OBJECTIF** : Valider la robustesse de l'aliasing sémantique et l'étalonnage des 4 pipes.

## 1. Scénarios de Stress-Test (Cas Limites)

### a. Dérive de Slot Complexe
- Créer un test `v7_complex_aliasing.test.ts`.
- Simuler un moteur esclave qui s'interface avec une face située au milieu d'un contrat de 16 faces.
- **Vérification** : L'esclave doit lire/écrire exactement au bon endroit sans décalage de 1 float.

### b. Collision de Types (Standard vs Atomique)
- Configurer un contrat où les faces atomiques et standards sont entremêlées.
- **Vérification** : Le `GpuDispatcher` doit séparer correctement les données dans `main_pipe` (Binding 0) et `sync_pipe` (Binding 1).

### c. Multi-Composants Halo
- Tester le `HaloExchangePass` avec une face `vec4` (4 composants).
- **Vérification** : Le kernel doit synchroniser les 4 composants. (Bug historique : seul le premier était copié).

## 2. Détection de Régressions (Audit WGSL)
- Utiliser le mode `debug` pour auditer les headers générés.
- Vérifier que `_hypercube_read_...` pointe bien vers `main_pipe` et non plus vers `data`.

---
*Assigné à : @qa-engineer*
