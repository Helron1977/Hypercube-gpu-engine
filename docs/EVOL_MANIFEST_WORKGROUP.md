# Evolution : Contrôle Granulaire du Workgroup via Manifeste

## État des lieux (V7.1)
Le framework impose l'utilisation des constantes `HYPERCUBE_WG_X/Y/Z` via un auditeur lexical. Le `GpuDispatcher` calcule automatiquement la taille optimale (~256 invocations) pour maximiser l'occupation GPU.

## Objectif (V7.3+)
Permettre au développeur de surcharger l'auto-tuning du Dispatcher directement depuis le manifeste de simulation pour des algorithmes spécifiques (Réductions, Tris, LBM complexes).

## Proposition technique
Ajouter un champ optionnel `workgroup` dans la configuration du manifeste :

```json
{
  "config": {
    "dimensions": { "nx": 1024, "ny": 1024 },
    "workgroup": [256, 1, 1],
    "engine": "MySpecialEngine"
  }
}
```

### Impacts :
1.  **GpuDispatcher** : Doit lire `config.workgroup` et le passer au `PipelineCache` au lieu d'utiliser `calculateWorkgroupLimits()`.
2.  **PipelineCache** : Injectera les valeurs du manifeste dans les `Constants` du pipeline WebGPU.
3.  **Audit** : L'auditeur lexical restera identique, car le shader continuera d'utiliser les mêmes constantes `HYPERCUBE_WG_*`, seules leurs valeurs numériques changeront.

---
*Note de l'Architecte (@architect) - 2026-04-07*
