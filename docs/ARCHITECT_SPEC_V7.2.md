# SPECIFICATION ARCHITECTE : REFACTORING MASTERBUFFER (V7.2)

Cette spécification définit les nouveaux composants qui remplaceront la logique interne du `MasterBuffer`.

## 1. COMPOSANT : GpuStorage (Allocation Physique 4-Pipe)
**Rôle** : Propriétaire exclusif des ressources `GPUBuffer` isolées par Pipes.

### STRUCTURE (Standard V7.1) :
- `gpuBuffer`: **Pipe 0 (Main)** @ Binding 0
- `gpuAtomicBuffer`: **Pipe 1 (Sync)** @ Binding 1
- `Exchange Metadata`: **Pipe 2 (Exchange)** @ Binding 2
- `gpuGlobalBuffer`: **Pipe 3 (Control)** @ Binding 3
- `Uniforms`: **Binding 4**

### COMPORTEMENTS ATTENDUS :
- Allocation conditionnelle (0 Octet = Pas de buffer).
- Résolution des adresses via `MemoryLayout.getFaceBaseOffset("name")` uniquement.
- Support de l'aliasing sémantique (MasterBuffer injecté dans les sous-moteurs).

---

## 2. COMPOSANT : MemoryTransferEngine (Transport & IO)
**Rôle** : Orchestrateur des transferts bit-à-bit entre CPU et GPU.

### FONCTIONS À TRANSFÉRER :
- `syncFacesToHost(faces)` : Copie depuis `gpuBuffer/gpuAtomicBuffer` vers `rawBuffer` via un staging buffer unifié.
- `syncToDevice()` : `writeBuffer` du `rawBuffer` vers les buffers GPU respectifs.
- `readGlobalData(name)` : Copie unitaire d'une variable globale vers un buffer host typé.
- `syncGlobalsToDevice()` / `syncGlobalsToHost()`.

### CONTRAINTES TDD :
- Masquage des détails de `CommandEncoder` pour le reste du système.
- Validation des offsets physiques via `MemoryLayout.getFaceOffset()`.

---

## 3. COMPOSANT : LogicalPartitionMapper (Mapping Logique)
**Rôle** : Transformation de l'espace d'indexation linéaire en vues typées.

### FONCTIONS :
- `map()` : Retourne une `Map<string, IPhysicalChunk>` contenant les `Float32Array` réferençant le `rawBuffer`.
- Utilise `MemoryLayout.getLogicalFaceOffset()` pour chaque chunk/face.

---

## 4. COMPOSANT : GpuIoSubsystem (Interface Unifiée) [NOUVEAU]
**Rôle** : Façade de haut niveau pour toutes les opérations d'E/S et de diagnostic du moteur.

### FONCTIONS DÉLÉGUÉES :
- `readFace(faceName)` : Synchronisation automatique et extraction des données (sans ghosts).
- `readInnerFace(chunkId, faceName)` : Extraction spatiale via `LogicalPartitionMapper`.
- `writeInnerFace(chunkId, faceName, data)` : Injection spatiale via `LogicalPartitionMapper`.
- `getFieldStats(faceName)` : Calcul de statistiques (min, max, avg, NaN) sur le host.
- `reduceField(faceName, source)` : Exécution de kernels de réduction via `GpuDispatcher`.

---

### ÉTAT FINAL (V7.2-Core) :
- **GpuEngine** : Orchestrateur pur (Compilation, Dispatch).
- **GpuIoSubsystem** : Gestionnaire d'E/S.
- **MasterBuffer** : Détenteur de la mémoire physique.
- **LogicalPartitionMapper** : Algorithmique de mapping.
