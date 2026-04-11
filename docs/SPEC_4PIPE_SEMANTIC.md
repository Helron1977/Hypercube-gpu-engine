# Spécification Hypercube V7.1 : Architecture 4-Pipe Semantic

Cette spécification définit le standard de communication entre le Host (CPU) et le Device (GPU) pour le framework Hypercube V7.1. L'objectif est de garantir une interopérabilité totale entre les différents moteurs (Océan, Requin, Particules) via une mémoire partagée et sémantique.

## 1. Contrat de Binding (Group 0)

Tous les kernels conformes à la V7.1 doivent respecter la hiérarchie de bindings suivante au sein du `Group 0` :

| Binding | Nom | Pipe / Rôle | Type WGSL | Accès |
| :--- | :--- | :--- | :--- | :--- |
| **0** | `main_pipe` | **Pipe 0 : Main** | `array<f32>` | `read_write` |
| **1** | `sync_pipe` | **Pipe 1 : Sync** | `array<atomic<i32>>` | `read_write` |
| **2** | `topology_pipe` | **Pipe 2 : Exchange** | `array<u32>` | `read` |
| **3** | `control_pipe` | **Pipe 3 : Control** | `array<f32>` | `read_write` |
| **4** | `uniforms` | **Uniforms** | `Uniforms` | `read` |

> [!IMPORTANT]
> Le `main_pipe` contient tous les champs scalaires et vectoriels standards. Les slots de parité (Ping-Pong) sont gérés par des offsets injectés dynamiquement via la structure `Uniforms`.

## 2. Parité et Ping-Pong

Le framework gère l'alternance temporelle via le `ParityManager`. 
- **Slot 0** (Now) : Données en cours de lecture.
- **Slot 1** (Next) : Cible de l'écriture.
- **Slot 2** (Old) : État précédent (pour les schémas d'intégration temporelle).

Les accesseurs générés (`read_u_Now`, `write_u_Next`) masquent la complexité de l'indexation physique.

## 3. Synchronisation D2H (Device-to-Host)

Depuis la version 7.1.2, la synchronisation est **asynchrone**.
L'appel `MasterBuffer.syncFacesToHost(faces)` :
1.  Enregistre une commande de copie GPU -> Staging.
2.  Soumet la queue.
3.  Attend `onSubmittedWorkDone()`.
4.  Mappe le staging buffer en mode lecture (`mapAsync`).
5.  Copie les données vers le `rawBuffer` (Host).

> [!WARNING]
> La latence de cette opération est proportionnelle au volume de données. Elle doit être utilisée avec parcimonie à chaque frame.

## 4. Workgroup Sizing Dynamique

Pour garantir l'extensibilité (Multi-GPU / Multi-Chunk), les dimensions des workgroups ne doivent jamais être codées en dur dans les kernels. Le framework injecte des constantes d'override (`override`) lors de la création du pipeline.

**Syntaxe Obligatoire :**
```wgsl
@compute @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)
```

Ces constantes sont synchronisées avec les capacités matérielles du dispositif et la topologie de la grille virtuelle.

**Usage pour la mémoire partagée :**
L'utilisation de ces constantes permet de déclarer de la mémoire `workgroup` (SRAM) couplée à la taille du thread-group sans connaître celle-ci à l'avance :
```wgsl
var<workgroup> cache : array<f32, HYPERCUBE_WG_X * HYPERCUBE_WG_Y>;
```

---
*Document de référence Hypercube V7.1.0-STABLE*
