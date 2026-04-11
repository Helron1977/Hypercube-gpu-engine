// src/mcp/mcp_server.ts
import { Server } from "@modelcontextprotocol/sdk/server/index.js";
import { StdioServerTransport } from "@modelcontextprotocol/sdk/server/stdio.js";
import { CallToolRequestSchema, ListToolsRequestSchema } from "@modelcontextprotocol/sdk/types.js";

// src/infrastructure/DataContract.ts
var DataContract = class {
  constructor(descriptor, _basePhysicalOffset = 0) {
    this.descriptor = descriptor;
    this._basePhysicalOffset = _basePhysicalOffset;
    if (this._basePhysicalOffset < 0) {
      throw new Error(`[DataContract] basePhysicalOffset must be non-negative. Got: ${this._basePhysicalOffset}`);
    }
    this.is3D = !!this.descriptor.requirements?.is3D;
    this.ghosts = this.descriptor.requirements?.ghostCells || 0;
    this.faceMappings = this.computeFaceMappings();
    this.globalMappings = this.computeGlobalMappings();
  }
  faceMappings;
  globalMappings;
  is3D;
  ghosts;
  /**
   * Physical slot offset in the shared buffer.
   */
  get basePhysicalOffset() {
    return this._basePhysicalOffset;
  }
  get name() {
    return this.descriptor.name;
  }
  get ghostCells() {
    return this.ghosts;
  }
  getFaceMappings() {
    return this.faceMappings;
  }
  getGlobalMappings() {
    return this.globalMappings;
  }
  getFace(name) {
    return this.faceMappings.find((f) => f.name === name);
  }
  getGlobal(name) {
    return this.globalMappings.find((g) => g.name === name);
  }
  calculateGlobalBytes() {
    if (this.globalMappings.length === 0) return 0;
    const last = this.globalMappings[this.globalMappings.length - 1];
    return last.byteOffset + last.count * 4;
  }
  calculateChunkBytes(nx, ny, nz, padding) {
    const floatSize = 4;
    const pNx = nx + padding * 2;
    const pNy = ny + padding * 2;
    const pNz = nz > 1 ? nz + padding * 2 : 1;
    const strideRow = Math.ceil(pNx / 16) * 16;
    const cellsPerFaceRaw = strideRow * pNy * pNz;
    const strideFace = Math.ceil(cellsPerFaceRaw / 4) * 4;
    let totalSlots = 0;
    for (const f of this.faceMappings) {
      totalSlots += f.numComponents * f.numSlots;
    }
    return strideFace * floatSize * totalSlots;
  }
  computeFaceMappings() {
    const faces = this.descriptor.faces || [];
    let logicalOffset = 0;
    let physicalOffset = this.basePhysicalOffset;
    return faces.map((face, index) => {
      const isSync = !!face.isSynchronized;
      const isPP = !!face.isPingPong;
      const needsRotation = isSync || isPP;
      const numComponents = face.numComponents !== void 0 ? face.numComponents : face.type === "scalar" ? 1 : face.type === "vector" ? 3 : face.type === "tensor" ? this.is3D ? 27 : 9 : face.type === "tensor3D" ? 27 : 1;
      const numSlots = face.numSlots || (needsRotation ? 2 : 1);
      const mapping = {
        faceIndex: index,
        name: face.name,
        type: face.type,
        requiresSync: isSync,
        isPingPong: needsRotation,
        numSlots,
        numComponents,
        pointerOffset: logicalOffset,
        physicalOffset
      };
      logicalOffset += numSlots;
      physicalOffset += numSlots * numComponents;
      return mapping;
    });
  }
  computeGlobalMappings() {
    const globals = this.descriptor.globals || [];
    let offset = 0;
    return globals.map((g) => {
      const mapping = {
        name: g.name,
        type: g.type,
        count: g.count,
        byteOffset: offset
      };
      offset += g.count * 4;
      return mapping;
    });
  }
  get requirements() {
    return {
      is3D: this.is3D,
      ghosts: this.ghosts
    };
  }
  get rules() {
    return this.descriptor.rules || [];
  }
};

// src/topology/ChunkId.ts
var ChunkId = class {
  /**
   * The default identifier for the first chunk (0,0,0).
   */
  static FIRST = "chunk_0_0_0";
  /**
   * Generate a semantic chunk ID from coordinates.
   */
  static from(x, y, z = 0) {
    return `chunk_${x}_${y}_${z}`;
  }
  /**
   * Predicate to check if a string follows the chunk ID convention.
   */
  static isValid(id) {
    return /^chunk_\d+_\d+_\d+$/.test(id);
  }
  /**
   * Extract coordinates from a chunk ID.
   */
  static parse(id) {
    const match = id.match(/^chunk_(\d+)_(\d+)_(\d+)$/);
    if (!match) return null;
    return {
      x: parseInt(match[1], 10),
      y: parseInt(match[2], 10),
      z: parseInt(match[3], 10)
    };
  }
};

// src/topology/MapConstructor.ts
var MapConstructor = class {
  buildMap(dims, chunks, globalBoundaries) {
    const virtualChunks = [];
    const numZ = chunks.z || 1;
    const getLocalSize = (total, count, index) => {
      const base = Math.floor(total / count);
      const remainder = total % count;
      return index < remainder ? base + 1 : base;
    };
    for (let cz = 0; cz < numZ; cz++) {
      const localNz = getLocalSize(dims.nz || 1, numZ, cz);
      for (let cy = 0; cy < chunks.y; cy++) {
        const localNy = getLocalSize(dims.ny, chunks.y, cy);
        for (let cx = 0; cx < chunks.x; cx++) {
          const localNx = getLocalSize(dims.nx, chunks.x, cx);
          const chunkId = ChunkId.from(cx, cy, cz);
          const joints = [];
          const uid = virtualChunks.length;
          const faces = [
            "left",
            "right",
            "top",
            "bottom",
            "front",
            "back",
            "top-left",
            "top-right",
            "bottom-left",
            "bottom-right",
            "front-left",
            "front-right",
            "front-top",
            "front-bottom",
            "back-left",
            "back-right",
            "back-top",
            "back-bottom",
            "front-top-left",
            "front-top-right",
            "front-bottom-left",
            "front-bottom-right",
            "back-top-left",
            "back-top-right",
            "back-bottom-left",
            "back-bottom-right"
          ];
          faces.forEach((f) => {
            const joint = this.deduceJoint(cx, cy, cz, f, chunks, globalBoundaries);
            if (joint) joints.push(joint);
          });
          virtualChunks.push({
            uid,
            x: cx,
            y: cy,
            z: cz,
            id: chunkId,
            joints,
            localDimensions: { nx: localNx, ny: localNy, nz: localNz }
          });
        }
      }
    }
    return virtualChunks;
  }
  deduceJoint(cx, cy, cz, face, chunks, globalBoundaries) {
    let dx = 0;
    let dy = 0;
    let dz = 0;
    switch (face) {
      case "left":
        dx = -1;
        break;
      case "right":
        dx = 1;
        break;
      case "top":
        dy = -1;
        break;
      case "bottom":
        dy = 1;
        break;
      case "front":
        dz = -1;
        break;
      case "back":
        dz = 1;
        break;
      case "top-left":
        dx = -1;
        dy = -1;
        break;
      case "top-right":
        dx = 1;
        dy = -1;
        break;
      case "bottom-left":
        dx = -1;
        dy = 1;
        break;
      case "bottom-right":
        dx = 1;
        dy = 1;
        break;
      case "front-left":
        dx = -1;
        dz = -1;
        break;
      case "front-right":
        dx = 1;
        dz = -1;
        break;
      case "front-top":
        dy = -1;
        dz = -1;
        break;
      case "front-bottom":
        dy = 1;
        dz = -1;
        break;
      case "back-left":
        dx = -1;
        dz = 1;
        break;
      case "back-right":
        dx = 1;
        dz = 1;
        break;
      case "back-top":
        dy = -1;
        dz = 1;
        break;
      case "back-bottom":
        dy = 1;
        dz = 1;
        break;
      case "front-top-left":
        dx = -1;
        dy = -1;
        dz = -1;
        break;
      case "front-top-right":
        dx = 1;
        dy = -1;
        dz = -1;
        break;
      case "front-bottom-left":
        dx = -1;
        dy = 1;
        dz = -1;
        break;
      case "front-bottom-right":
        dx = 1;
        dy = 1;
        dz = -1;
        break;
      case "back-top-left":
        dx = -1;
        dy = -1;
        dz = 1;
        break;
      case "back-top-right":
        dx = 1;
        dy = -1;
        dz = 1;
        break;
      case "back-bottom-left":
        dx = -1;
        dy = 1;
        dz = 1;
        break;
      case "back-bottom-right":
        dx = 1;
        dy = 1;
        dz = 1;
        break;
    }
    let nx = cx + dx;
    let ny = cy + dy;
    let nz = cz + dz;
    const numZ = chunks.z || 1;
    const wrap = (val, max) => (val + max) % max;
    const isOutX = nx < 0 || nx >= chunks.x;
    const isOutY = ny < 0 || ny >= chunks.y;
    const isOutZ = nz < 0 || nz >= numZ;
    if (!isOutX && !isOutY && !isOutZ) {
      return { role: "joint", face, neighborId: ChunkId.from(nx, ny, nz) };
    }
    const bounds = globalBoundaries || {};
    const isPeriodic = (dirRole) => dirRole === "periodic" || bounds.all?.role === "periodic";
    const isXPeriodic = dx === -1 && isPeriodic(bounds.left?.role) || dx === 1 && isPeriodic(bounds.right?.role);
    const isYPeriodic = dy === -1 && isPeriodic(bounds.top?.role) || dy === 1 && isPeriodic(bounds.bottom?.role);
    const isZPeriodic = dz === -1 && isPeriodic(bounds.front?.role) || dz === 1 && isPeriodic(bounds.back?.role);
    if (isOutX && !isXPeriodic || isOutY && !isYPeriodic || isOutZ && !isZPeriodic) {
      if (dx !== 0 && dy === 0 && dz === 0 && isOutX) return { role: (dx === -1 ? bounds.left : bounds.right)?.role || "wall", face };
      if (dy !== 0 && dx === 0 && dz === 0 && isOutY) return { role: (dy === -1 ? bounds.top : bounds.bottom)?.role || "wall", face };
      if (dz !== 0 && dx === 0 && dy === 0 && isOutZ) return { role: (dz === -1 ? bounds.front : bounds.back)?.role || "wall", face };
      return void 0;
    }
    return {
      role: "joint",
      face,
      neighborId: ChunkId.from(
        isOutX ? wrap(nx, chunks.x) : nx,
        isOutY ? wrap(ny, chunks.y) : ny,
        isOutZ ? wrap(nz, numZ) : nz
      )
    };
  }
};

// src/topology/VirtualGrid.ts
var VirtualGrid = class {
  constructor(config, descriptor, basePhysicalOffset = 0, mapConstructor = new MapConstructor()) {
    this.config = config;
    this.dataContract = new DataContract(descriptor, basePhysicalOffset);
    const chunks = config.chunks || { x: 1, y: 1, z: 1 };
    this.chunks = mapConstructor.buildMap(
      config.dimensions,
      chunks,
      config.boundaries
    );
  }
  chunks;
  dataContract;
  get params() {
    return this.config.params;
  }
  get dimensions() {
    return this.config.dimensions;
  }
  get chunkLayout() {
    const c = this.config.chunks || { x: 1, y: 1, z: 1 };
    return {
      x: c.x,
      y: c.y,
      z: c.z || 1
    };
  }
  findChunkAt(x, y, z = 0) {
    let qx = x, qy = y, qz = z;
    return this.chunks.find((c) => c.x === qx && c.y === qy && c.z === qz);
  }
  getObjectsInChunk(chunk, t = 0) {
    if (!this.config.objects) return [];
    let chunkX0 = 0;
    let chunkY0 = 0;
    for (const c of this.chunks) {
      if (c.y === chunk.y && c.z === chunk.z && c.x < chunk.x) chunkX0 += c.localDimensions.nx;
      if (c.x === chunk.x && c.z === chunk.z && c.y < chunk.y) chunkY0 += c.localDimensions.ny;
    }
    const chunkX1 = chunkX0 + chunk.localDimensions.nx;
    const chunkY1 = chunkY0 + chunk.localDimensions.ny;
    return this.config.objects.filter((obj) => {
      let posX = obj.position.x;
      let posY = obj.position.y;
      if (obj.animation?.velocity) {
        posX += obj.animation.velocity.x * t;
        posY += obj.animation.velocity.y * t;
      }
      const radius = obj.influence?.radius || 0;
      const objX0 = posX - radius;
      const objX1 = posX + obj.dimensions.w + radius;
      const objY0 = posY - radius;
      const objY1 = posY + obj.dimensions.h + radius;
      return !(objX1 < chunkX0 || objX0 > chunkX1 || objY1 < chunkY0 || objY0 > chunkY1);
    });
  }
};

// src/memory/MemoryLayout.ts
var MemoryLayout = class {
  constructor(vGrid, basePhysicalOffset = 0) {
    this.vGrid = vGrid;
    this.basePhysicalOffset = basePhysicalOffset;
    const dataContract = this.vGrid.dataContract;
    this.faceMappings = dataContract.getFaceMappings();
    this.globalMappings = dataContract.getGlobalMappings();
    let maxNx = 0, maxNy = 0, maxNz = 0;
    for (const chunk of this.vGrid.chunks) {
      maxNx = Math.max(maxNx, chunk.localDimensions.nx);
      maxNy = Math.max(maxNy, chunk.localDimensions.ny);
      maxNz = Math.max(maxNz, chunk.localDimensions.nz);
    }
    const ghosts = dataContract.requirements?.ghosts ?? dataContract.descriptor?.requirements?.ghostCells ?? 0;
    const is3D = dataContract.requirements?.is3D ?? dataContract.descriptor?.requirements?.is3D ?? false;
    this.pNx = maxNx + 2 * ghosts;
    this.pNy = maxNy + 2 * ghosts;
    this.pNz = maxNz > 1 ? maxNz + 2 * ghosts : 1;
    this.strideRow = Math.ceil(this.pNx / 16) * 16;
    this.sliceSize = this.strideRow * this.pNy;
    this.cellsPerFace = this.sliceSize * this.pNz;
    this.strideFace = Math.ceil(this.cellsPerFace / 4) * 4;
    this.totalStandardSlotsPerChunk = this.faceMappings.filter((f) => !(f.type || "scalar").startsWith("atomic")).reduce((acc, f) => acc + f.numComponents * f.numSlots, 0);
    this.totalAtomicSlotsPerChunk = this.faceMappings.filter((f) => (f.type || "scalar").startsWith("atomic")).reduce((acc, f) => acc + f.numComponents * f.numSlots, 0);
    const rawStandardStride = this.totalStandardSlotsPerChunk * this.strideFace;
    const rawAtomicStride = this.totalAtomicSlotsPerChunk * this.strideFace;
    const bytesStandardAligned = Math.ceil(rawStandardStride * 4 / 256) * 256;
    this.strideChunkStandard = bytesStandardAligned / 4;
    const bytesAtomicAligned = Math.ceil(rawAtomicStride * 4 / 256) * 256;
    this.strideChunkAtomic = bytesAtomicAligned / 4;
    this.standardByteLength = this.vGrid.chunks.length * bytesStandardAligned;
    this.atomicByteLength = this.vGrid.chunks.length * bytesAtomicAligned;
    this.byteLength = this.standardByteLength + this.atomicByteLength;
    let currentFaceIndex = 0;
    for (const m of this.faceMappings) {
      m.faceIndex = currentFaceIndex;
      currentFaceIndex += (m.numComponents || 1) * (m.numSlots || 1);
    }
    const totalUsefulSlots = this.totalStandardSlotsPerChunk + this.totalAtomicSlotsPerChunk;
    const usefulCellsPerFace = this.pNx * this.pNy * this.pNz;
    const usefulBytes = this.vGrid.chunks.length * totalUsefulSlots * usefulCellsPerFace * 4;
    this.efficiencyRatio = usefulBytes / (this.byteLength || 1);
  }
  /** Dimensions including ghosts. */
  pNx;
  pNy;
  pNz;
  cellsPerFace;
  // Total cells per face including row padding
  /** Strides and alignment. */
  byteLength;
  strideRow;
  // Row alignment (multiple of 16 floats / 64 bytes)
  strideFace;
  // Face alignment (multiple of 4 floats / 16 bytes)
  sliceSize;
  // Row * Col stride for 3D slicing
  strideChunkStandard;
  // Standard buffer chunk alignment (multiple of 256 bytes)
  strideChunkAtomic;
  // Atomic buffer chunk alignment (multiple of 256 bytes)
  totalStandardSlotsPerChunk;
  totalAtomicSlotsPerChunk;
  standardByteLength;
  atomicByteLength;
  basePhysicalOffset;
  // Base offset for aliasing (physical slots)
  get globalByteLength() {
    return this.vGrid.dataContract.calculateGlobalBytes();
  }
  get totalSlotsPerChunk() {
    return this.totalStandardSlotsPerChunk + this.totalAtomicSlotsPerChunk;
  }
  /** Efficiency ratio (useful/allocated). */
  efficiencyRatio;
  // State
  faceMappings;
  globalMappings;
  /**
   * Get binding index for face.
   * v7.1 Pipe Standard: 0=Main, 1=Sync (Atomic), 2=Exchange (Shared)
   */
  getBinding(faceIdx) {
    if (faceIdx < 0 || faceIdx >= this.faceMappings.length) throw new Error(`Out of bounds Face Index: ${faceIdx}`);
    const fm = this.faceMappings[faceIdx];
    const type = fm.type || "scalar";
    if (type.startsWith("atomic")) return 1;
    return 0;
  }
  /**
   * Get face offset (float32, absolute in GPU/Host buffer).
   * Includes aliasing (basePhysicalOffset).
   */
  getFaceOffset(chunkIdx, faceIdx, slotIdx = 0) {
    const binding = this.getBinding(faceIdx);
    const strideChunk = binding === 0 ? this.strideChunkStandard : this.strideChunkAtomic;
    let offset = chunkIdx * strideChunk;
    if (binding === 0) {
      offset += this.basePhysicalOffset * this.strideFace;
    }
    for (let i = 0; i < faceIdx; i++) {
      if (this.getBinding(i) === binding) {
        const fm = this.faceMappings[i];
        offset += fm.numComponents * fm.numSlots * this.strideFace;
      }
    }
    const targetFace = this.faceMappings[faceIdx];
    if (slotIdx >= targetFace.numSlots) throw new Error(`Out of bounds Slot Index: ${slotIdx} for face ${targetFace.name}`);
    offset += slotIdx * targetFace.numComponents * this.strideFace;
    return offset;
  }
  /**
   * Get physical face offset (Alias for getFaceOffset for clarity).
   */
  getPhysicalFaceOffset(chunkIdx, faceIdx, slotIdx = 0) {
    return this.getFaceOffset(chunkIdx, faceIdx, slotIdx);
  }
  /**
   * Resolve face index by name.
   */
  getFaceIdx(name) {
    const idx = this.faceMappings.findIndex((f) => f.name === name);
    if (idx === -1) throw new Error(`Face '${name}' not found in layout.`);
    return idx;
  }
  /**
   * Get base offset of a face (physical slots relative to buffer start).
   */
  getFaceBaseOffset(name) {
    const faceIdx = this.getFaceIdx(name);
    const binding = this.getBinding(faceIdx);
    if (binding !== 0) throw new Error(`getFaceBaseOffset only supported for Pipe 0 (Standard).`);
    let slotOffset = this.basePhysicalOffset;
    for (let i = 0; i < faceIdx; i++) {
      if (this.getBinding(i) === 0) {
        const fm = this.faceMappings[i];
        slotOffset += fm.numComponents * fm.numSlots;
      }
    }
    return slotOffset;
  }
  /**
   * Get global offset (float32).
   */
  getGlobalOffset(name) {
    const gm = this.globalMappings.find((g) => g.name === name);
    if (!gm) throw new Error(`Global variable '${name}' not found.`);
    return gm.byteOffset / 4;
  }
  /**
   * Logical address calculation for staging buffers (Relative to Engine Start).
   */
  getLogicalFaceOffset(chunkIdx, faceIdx, slotIdx = 0) {
    const binding = this.getBinding(faceIdx);
    const bufferOffset = binding === 0 ? 0 : this.standardByteLength / 4;
    let offset = this.getFaceOffset(chunkIdx, faceIdx, slotIdx);
    if (binding === 0) {
      offset -= this.basePhysicalOffset * this.strideFace;
    }
    return bufferOffset + offset;
  }
  /**
   * Face mappings snapshot.
   */
  getFaceMappingsSnapshot() {
    return [...this.faceMappings];
  }
  /**
   * Resolves the mapping context for a specific chunk.
   */
  getMappingContext(chunkId) {
    const chunk = this.vGrid.chunks.find((c) => c.id === chunkId);
    if (!chunk) throw new Error(`[MemoryLayout] Unknown chunk ID: ${chunkId}`);
    const { nx, ny, nz } = chunk.localDimensions;
    const ghosts = this.vGrid.dataContract.requirements?.ghosts ?? this.vGrid.dataContract.descriptor?.requirements?.ghostCells ?? 0;
    return {
      nx,
      ny,
      nz: nz || 1,
      ghosts,
      strideRow: this.strideRow,
      sliceSize: this.sliceSize
    };
  }
};

// src/memory/GpuStorage.ts
var GpuStorage = class {
  constructor(device, layout, options = {}) {
    this.device = device;
    this.layout = layout;
    this.gpuBuffer = options.gpuBuffer || device.createBuffer({
      label: "hypercube_master_buffer",
      size: layout.standardByteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
    });
    if (layout.atomicByteLength > 0) {
      this.gpuAtomicBuffer = options.gpuAtomicBuffer || device.createBuffer({
        label: "hypercube_atomic_buffer",
        size: layout.atomicByteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      });
    }
    const globalSize = layout.globalByteLength;
    if (globalSize > 0) {
      this.gpuGlobalBuffer = options.gpuGlobalBuffer || device.createBuffer({
        label: "hypercube_global_buffer",
        size: Math.max(globalSize, 16),
        // WGSL alignment (16 bytes)
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST
      });
      this.gpuGlobalStagingBuffer = options.gpuGlobalStagingBuffer || device.createBuffer({
        label: "hypercube_global_staging",
        size: Math.max(globalSize, 16),
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
      });
    }
    this.stagingBuffer = options.stagingBuffer || device.createBuffer({
      label: "hypercube_unified_staging",
      size: Math.max(layout.standardByteLength + layout.atomicByteLength, 1024),
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST
    });
  }
  gpuBuffer;
  gpuAtomicBuffer;
  gpuGlobalBuffer;
  gpuGlobalStagingBuffer;
  stagingBuffer;
  /**
   * Destroy resources.
   */
  destroy() {
    this.gpuBuffer.destroy();
    this.gpuAtomicBuffer?.destroy();
    this.gpuGlobalBuffer?.destroy();
    this.gpuGlobalStagingBuffer?.destroy();
    this.stagingBuffer.destroy();
  }
};

// src/topology/GridAbstractions.ts
var GpuChunk = class {
  constructor(virtual, physical) {
    this.virtual = virtual;
    this.physical = physical;
  }
  get id() {
    return this.virtual.id;
  }
  get x() {
    return this.virtual.x;
  }
  get y() {
    return this.virtual.y;
  }
  get z() {
    return this.virtual.z;
  }
  /**
   * Shortcut to access face data for this chunk.
   */
  getFace(faceIndex) {
    return this.physical.faces[faceIndex];
  }
};

// src/memory/LogicalPartitionMapper.ts
var LogicalPartitionMapper = class {
  constructor(layout, hostMemoryOrBuffer) {
    this.layout = layout;
    if (hostMemoryOrBuffer instanceof ArrayBuffer) {
      this.standard = hostMemoryOrBuffer;
      this.atomic = new ArrayBuffer(0);
    } else {
      this.standard = hostMemoryOrBuffer.standard;
      this.atomic = hostMemoryOrBuffer.atomic;
    }
  }
  standard;
  atomic;
  /**
   * Maps virtual chunks to physical views in the host memory.
   * Segments the MasterBuffer into a Map of IPhysicalChunk.
   */
  map() {
    const chunkViews = /* @__PURE__ */ new Map();
    const faceMappings = this.layout.vGrid.dataContract.getFaceMappings();
    const chunks = this.layout.vGrid.chunks;
    if (!chunks) throw new Error("[LogicalPartitionMapper] vGrid.chunks is undefined.");
    chunks.forEach((chunk, chunkIdx) => {
      const faces = [];
      faceMappings.forEach((m, faceIdx) => {
        const numSlots = m.numSlots || 1;
        for (let s = 0; s < numSlots; s++) {
          const offset = this.layout.getFaceOffset(chunkIdx, faceIdx, s);
          const length = this.layout.strideFace;
          const binding = this.layout.getBinding(faceIdx);
          const source = binding === 0 ? this.standard : this.atomic;
          faces.push(new Float32Array(source, offset * 4, length));
        }
      });
      const physicalChunk = { id: chunk.id, faces };
      chunkViews.set(chunk.id, new GpuChunk(chunk, physicalChunk));
    });
    return chunkViews;
  }
  /**
   * Extracts a logical "inner" view from a physical buffer.
   * Effectively removes ghost cells and ignores row-stride padding.
   */
  static extractInner(physicalBuffer, context, destination) {
    const { nx, ny, nz, ghosts } = context;
    if (ghosts === 0) return physicalBuffer;
    const innerData = destination || new Float32Array(nx * ny * nz);
    this.transfer(innerData, physicalBuffer, context, false);
    return innerData;
  }
  /**
   * Injects logical "inner" data into a physical buffer.
   * Restores ghost cell padding and enforces row-stride alignment for GPU ingestion.
   */
  static injectInner(logicalData, physicalBuffer, context) {
    const { nx, ny, nz, ghosts } = context;
    const input = logicalData instanceof Float32Array ? logicalData : new Float32Array(logicalData);
    if (ghosts === 0) {
      physicalBuffer.set(input);
      return;
    }
    this.transfer(input, physicalBuffer, context, true);
  }
  /**
   * Core spatial transformation engine.
   * Unifies logical-to-physical and physical-to-logical transfers.
   * 
   * SPATIAL MAPPING MECHANISM:
   * 1. Linearizes the logical space: Index = (z * ny * nx) + (y * nx) + x.
   * 2. Maps to Physical Space:
   *    - Z-Offset: (z + ghosts) * sliceSize.
   *    - Y-Offset: (y + ghosts) * strideRow.
   *    - X-Offset: ghosts + x.
   * 3. Alignment: strideRow is typically ceil((nx + 2*ghosts) / 16) * 16.
   * 
   * @param logical The logical buffer (nx * ny * nz).
   * @param physical The physical partition (strideFace).
   * @param context Mapping metadata (strides, padding).
   * @param toPhysical If true, copies logical -> physical. Otherwise physical -> logical.
   */
  static transfer(logical, physical, context, toPhysical) {
    const { nx, ny, nz, ghosts, strideRow, sliceSize } = context;
    let logIdx = 0;
    for (let z = 0; z < nz; z++) {
      const zOff = nz > 1 ? z + ghosts : 0;
      for (let y = 0; y < ny; y++) {
        const yOff = y + ghosts;
        const physStart = zOff * sliceSize + yOff * strideRow + ghosts;
        if (toPhysical) {
          physical.set(logical.subarray(logIdx, logIdx + nx), physStart);
        } else {
          logical.set(physical.subarray(physStart, physStart + nx), logIdx);
        }
        logIdx += nx;
      }
    }
  }
};

// src/memory/MemoryTransferEngine.ts
var MemoryTransferEngine = class {
  constructor(device, vGrid, layout, storage, memory) {
    this.device = device;
    this.vGrid = vGrid;
    this.layout = layout;
    this.storage = storage;
    this.memory = memory;
  }
  stagingMappingPromise = null;
  globalMappingPromise = null;
  /**
   * Sync host buffer to GPU.
   */
  syncToDevice() {
    const queue = this.device.queue;
    const physicalOffsetBytes = this.layout.basePhysicalOffset * this.layout.strideFace * 4;
    queue.writeBuffer(
      this.storage.gpuBuffer,
      physicalOffsetBytes,
      new Uint8Array(this.memory.standard),
      0,
      this.layout.standardByteLength
    );
    if (this.storage.gpuAtomicBuffer && this.layout.atomicByteLength > 0) {
      queue.writeBuffer(
        this.storage.gpuAtomicBuffer,
        0,
        new Uint8Array(this.memory.atomic),
        0,
        this.layout.atomicByteLength
      );
    }
  }
  /**
   * Sync faces from GPU to host staging buffer.
   */
  syncFacesToHost(faces, encoder) {
    const faceMappings = this.layout.getFaceMappingsSnapshot();
    const chunks = this.vGrid.chunks;
    for (const faceRef of faces) {
      const faceIdx = typeof faceRef === "string" ? faceMappings.findIndex((f) => f.name === faceRef) : faceRef;
      if (faceIdx === -1) continue;
      const binding = this.layout.getBinding(faceIdx);
      const gpuSource = binding === 0 ? this.storage.gpuBuffer : this.storage.gpuAtomicBuffer;
      if (!gpuSource) continue;
      const mapping = faceMappings[faceIdx];
      for (let sIdx = 0; sIdx < mapping.numSlots; sIdx++) {
        for (let chunkIdx = 0; chunkIdx < chunks.length; chunkIdx++) {
          const gpuOffset = this.layout.getPhysicalFaceOffset(chunkIdx, faceIdx, sIdx) * 4;
          const cpuOffset = this.layout.getLogicalFaceOffset(chunkIdx, faceIdx, sIdx) * 4;
          const bytesPerSlot = mapping.numComponents * this.layout.strideFace * 4;
          encoder.copyBufferToBuffer(
            gpuSource,
            gpuOffset,
            this.storage.stagingBuffer,
            cpuOffset,
            bytesPerSlot
          );
        }
      }
    }
  }
  /**
   * @internal DIAGNOSTIC/TEST ONLY.
   * Map the staging buffer and copy the required data back into the rawBuffer.
   * WARNING: Heavy VRAM->RAM sync. Do not use in real-time loops.
   * Enforces serial access to ensure no concurrent mapAsync calls.
   */
  async pullFromStaging(faces) {
    while (this.stagingMappingPromise) {
      await this.stagingMappingPromise;
    }
    const staging = this.storage.stagingBuffer;
    const faceMappings = this.layout.getFaceMappingsSnapshot();
    const chunks = this.vGrid.chunks;
    let resolveMapping = () => {
    };
    this.stagingMappingPromise = new Promise((resolve2) => {
      resolveMapping = resolve2;
    });
    try {
      await staging.mapAsync(GPUMapMode.READ);
      const mappedArray = new Uint8ClampedArray(staging.getMappedRange());
      for (const faceRef of faces) {
        const faceIdx = typeof faceRef === "string" ? faceMappings.findIndex((f) => f.name === faceRef) : faceRef;
        if (faceIdx === -1) continue;
        const mapping = faceMappings[faceIdx];
        const binding = this.layout.getBinding(faceIdx);
        const destinationBuffer = binding === 0 ? this.memory.standard : this.memory.atomic;
        for (let sIdx = 0; sIdx < mapping.numSlots; sIdx++) {
          for (let chunkIdx = 0; chunkIdx < chunks.length; chunkIdx++) {
            const bytesPerSlot = mapping.numComponents * this.layout.strideFace * 4;
            const gpuCpuStagingOffset = this.layout.getLogicalFaceOffset(chunkIdx, faceIdx, sIdx) * 4;
            const hostBufferOffset = this.layout.getFaceOffset(chunkIdx, faceIdx, sIdx) * 4;
            new Uint8Array(destinationBuffer).set(
              new Uint8Array(mappedArray.buffer, mappedArray.byteOffset + gpuCpuStagingOffset, bytesPerSlot),
              hostBufferOffset
            );
          }
        }
      }
    } finally {
      staging.unmap();
      this.stagingMappingPromise = null;
      resolveMapping();
    }
  }
  /**
   * @internal DIAGNOSTIC/TEST ONLY.
   * Read global data.
   * WARNING: Heavy VRAM->RAM sync. Do not use in real-time loops.
   * Enforces serial access for the global staging buffer.
   */
  async readGlobalData(name) {
    while (this.globalMappingPromise) {
      await this.globalMappingPromise;
    }
    if (!this.storage.gpuGlobalBuffer || !this.storage.gpuGlobalStagingBuffer) {
      throw new Error("Global storage not initialized.");
    }
    const mapping = this.vGrid.dataContract.getGlobal(name);
    if (!mapping) throw new Error(`Global variable '${name}' not found.`);
    let resolveMapping = () => {
    };
    this.globalMappingPromise = new Promise((resolve2) => {
      resolveMapping = resolve2;
    });
    try {
      const encoder = this.device.createCommandEncoder();
      encoder.copyBufferToBuffer(
        this.storage.gpuGlobalBuffer,
        0,
        this.storage.gpuGlobalStagingBuffer,
        0,
        this.layout.globalByteLength
      );
      this.device.queue.submit([encoder.finish()]);
      const globalBuffer = this.storage.gpuGlobalStagingBuffer;
      await globalBuffer.mapAsync(GPUMapMode.READ);
      const fullRange = globalBuffer.getMappedRange();
      const offset = mapping.byteOffset / 4;
      const count = mapping.count;
      const slice = new Float32Array(fullRange.slice(offset * 4, (offset + count) * 4));
      globalBuffer.unmap();
      return slice;
    } finally {
      this.globalMappingPromise = null;
      resolveMapping();
    }
  }
};

// src/memory/MasterBuffer.ts
var MasterBuffer = class {
  constructor(vGrid, parity, context, options, basePhysicalOffset = 0) {
    this.vGrid = vGrid;
    this.parity = parity;
    this.context = context;
    this.layout = new MemoryLayout(vGrid, basePhysicalOffset);
    this.globalBufferSize = this.layout.globalByteLength;
    const standard = this.allocate(options?.rawBuffer, this.layout.standardByteLength);
    const atomic = this.allocate(options?.rawAtomicBuffer, this.layout.atomicByteLength);
    const global = this.allocate(options?.rawGlobalBuffer, this.layout.globalByteLength);
    this.hostMemory = { standard, atomic, global };
    this.byteOffset = options?.byteOffset || 0;
    this.atomicOffset = options?.atomicOffset || 0;
    this.globalOffset = options?.globalOffset || 0;
    const device = context.device;
    this.storage = new GpuStorage(device, this.layout, options);
    this.mapper = new LogicalPartitionMapper(this.layout, this.hostMemory);
    this.transferEngine = new MemoryTransferEngine(device, vGrid, this.layout, this.storage, this.hostMemory);
    this.chunks = this.mapper.map();
    for (const mapping of this.layout.getFaceMappingsSnapshot()) {
      this.faceMappingCache.set(mapping.name, mapping);
    }
  }
  layout;
  hostMemory;
  storage;
  mapper;
  transferEngine;
  chunks = /* @__PURE__ */ new Map();
  faceMappingCache = /* @__PURE__ */ new Map();
  byteOffset = 0;
  atomicOffset = 0;
  globalOffset = 0;
  globalBufferSize = 0;
  allocate(provided, required) {
    return provided && provided.byteLength >= required ? provided : new ArrayBuffer(required);
  }
  // --- IMasterBuffer Implementation ---
  get rawBuffer() {
    return this.hostMemory.standard;
  }
  get rawAtomicBuffer() {
    return this.hostMemory.atomic;
  }
  get rawGlobalBuffer() {
    return this.hostMemory.global;
  }
  get byteLength() {
    return this.layout.byteLength;
  }
  get totalSlotsPerChunk() {
    return this.layout.totalSlotsPerChunk;
  }
  get strideFace() {
    return this.layout.strideFace;
  }
  get gpuBuffer() {
    return this.storage.gpuBuffer;
  }
  get gpuAtomicBuffer() {
    return this.storage.gpuAtomicBuffer;
  }
  get gpuGlobalBuffer() {
    return this.storage.gpuGlobalBuffer;
  }
  // Offset properties for GpuDispatcher (removed duplicate getters, using readonly properties)
  getChunk(chunkId) {
    const chunk = this.chunks.get(chunkId);
    if (!chunk) throw new Error(`Chunk '${chunkId}' not found in MasterBuffer.`);
    return chunk;
  }
  /**
   * @deprecated Use getChunk(chunkId).physical
   */
  getChunkViews(chunkId) {
    return this.getChunk(chunkId).physical;
  }
  syncToDevice() {
    this.transferEngine.syncToDevice();
  }
  syncGlobalsToDevice() {
    if (!this.gpuGlobalBuffer) return;
    this.context.device.queue.writeBuffer(this.gpuGlobalBuffer, 0, this.rawGlobalBuffer);
  }
  /**
   * Delegates global data retrieval to the internal transfer engine.
   */
  async readGlobalData(name) {
    return await this.transferEngine.readGlobalData(name);
  }
  async syncToHost() {
    const faceNames = this.layout.getFaceMappingsSnapshot().map((f) => f.name);
    await this.syncFacesToHost(faceNames);
  }
  async syncFacesToHost(faces) {
    const encoder = this.context.device.createCommandEncoder();
    this.transferEngine.syncFacesToHost(faces, encoder);
    this.context.device.queue.submit([encoder.finish()]);
    await this.context.device.queue.onSubmittedWorkDone();
    await this.transferEngine.pullFromStaging(faces);
  }
  setFaceData(chunkId, faceName, data, fillAllPingPong = false, parity) {
    const chunk = this.getChunk(chunkId);
    const mapping = this.faceMappingCache.get(faceName);
    if (!mapping) throw new Error(`Face '${faceName}' not found in contract.`);
    if (fillAllPingPong) {
      for (let s = 0; s < mapping.numSlots; s++) {
        chunk.physical.faces[mapping.faceIndex + s].set(data);
      }
    } else {
      const slot = parity !== void 0 ? parity : this.parity.getFaceIndices(faceName).slotWrite;
      chunk.physical.faces[mapping.faceIndex + slot].set(data);
    }
  }
  getFaceData(chunkId, faceName, parity) {
    const chunk = this.getChunk(chunkId);
    const mapping = this.faceMappingCache.get(faceName);
    if (!mapping) throw new Error(`Face '${faceName}' not found in contract.`);
    const slot = parity !== void 0 ? parity : this.parity.getFaceIndices(faceName).slotRead;
    return chunk.physical.faces[mapping.faceIndex + slot];
  }
  destroy() {
    this.storage.destroy();
  }
};

// src/mechanics/HaloExchange.ts
var HaloExchange = class {
  transferBuffer;
  bindGroupCache = /* @__PURE__ */ new Map();
  topologyCache = [];
  maxFaceDim1 = 0;
  maxFaceDim2 = 0;
  lastVGridVersion = "";
  lastMappings = [];
  constructor() {
  }
  /**
   * Executes the topological bulk copy on the GPU.
   */
  async execute(device, vGrid, buffer, uniformBuffer, dispatchMetadata, pipelineCache, getWgslHeader, kernels, encoder, workgroupSize) {
    const source = kernels["HaloExchange"];
    if (!source || vGrid.chunks.length <= 1) return;
    const metadata = await pipelineCache.getPipeline(
      device,
      "HaloExchange",
      source,
      getWgslHeader,
      "main",
      false,
      false,
      workgroupSize
    );
    const topologyChanged = this.resolveTopology(vGrid, dispatchMetadata, buffer.strideFace);
    if (this.topologyCache.length === 0) return;
    if (topologyChanged) {
      this.ensureBufferCapacity(device, this.topologyCache.length);
      this.writeTransferData(device);
    }
    const pass = encoder.beginComputePass({ label: "mechanics_halo_exchange" });
    pass.setPipeline(metadata.pipeline);
    const bindGroup = this.getOrCreateBindGroup(device, metadata.pipeline, buffer, uniformBuffer, metadata.usesAtomics);
    pass.setBindGroup(0, bindGroup);
    const wgX = workgroupSize?.x || 16;
    const wgY = workgroupSize?.y || 16;
    pass.dispatchWorkgroups(
      Math.ceil(this.maxFaceDim1 / wgX),
      Math.ceil(this.maxFaceDim2 / wgY),
      this.topologyCache.length
    );
    pass.end();
  }
  resolveTopology(vGrid, dispatchMetadata, stride) {
    const currentVersion = `${vGrid.chunks.length}_${vGrid.chunkLayout.x}_${vGrid.chunkLayout.y}`;
    if (this.lastVGridVersion === currentVersion && this.topologyCache.length > 0) return false;
    this.topologyCache = [];
    this.maxFaceDim1 = 0;
    this.maxFaceDim2 = 0;
    const mappings = vGrid.dataContract.getFaceMappings();
    const numSlots = mappings.filter((f) => !(f.type || "scalar").startsWith("atomic")).reduce((acc, f) => acc + f.numSlots * (f.numComponents || 1), 0);
    this.lastMappings = mappings;
    for (const meta of dispatchMetadata) {
      const vChunk = meta.vChunk;
      for (const joint of vChunk.joints) {
        if (joint.role !== "joint") continue;
        const neighbor = vGrid.chunks.find((c) => c.id === joint.neighborId);
        const neighborMeta = dispatchMetadata.find((m) => m.vChunk.id === neighbor?.id);
        if (!neighborMeta || !neighbor) continue;
        const dim = vChunk.localDimensions;
        const ghosts = vGrid.dataContract.requirements.ghosts || 0;
        const lx = dim.nx + 2 * ghosts;
        const ly = dim.ny + 2 * ghosts;
        const lz = (dim.nz || 1) > 1 ? (dim.nz || 1) + 2 * ghosts : 1;
        let axis = 0, srcPos = 0, dstPos = 0, size1 = 0, size2 = 0;
        switch (joint.face) {
          case "left":
            axis = 0;
            srcPos = neighbor.localDimensions.nx;
            dstPos = 0;
            break;
          case "right":
            axis = 0;
            srcPos = ghosts;
            dstPos = dim.nx + ghosts;
            break;
          case "bottom":
            axis = 1;
            srcPos = neighbor.localDimensions.ny;
            dstPos = 0;
            break;
          case "top":
            axis = 1;
            srcPos = ghosts;
            dstPos = dim.ny + ghosts;
            break;
          case "back":
            axis = 2;
            srcPos = neighbor.localDimensions.nz || 1;
            dstPos = 0;
            break;
          case "front":
            axis = 2;
            srcPos = ghosts;
            dstPos = ((dim.nz || 1) > 1 ? dim.nz || 1 : 1) + ghosts;
            break;
          default:
            continue;
        }
        if (axis === 0) {
          size1 = ly;
          size2 = lz;
        } else if (axis === 1) {
          size1 = lx;
          size2 = lz;
        } else {
          size1 = lx;
          size2 = ly;
        }
        this.maxFaceDim1 = Math.max(this.maxFaceDim1, size1);
        this.maxFaceDim2 = Math.max(this.maxFaceDim2, size2);
        this.topologyCache.push({
          srcBase: neighborMeta.dataOffset / 4,
          dstBase: meta.dataOffset / 4,
          stride,
          lx,
          ly,
          lz,
          numSlots,
          axis,
          srcPos,
          dstPos,
          size1,
          size2
        });
      }
    }
    this.lastVGridVersion = currentVersion;
    this.bindGroupCache.clear();
    return true;
  }
  ensureBufferCapacity(device, count) {
    const bytesNeeded = count * 12 * 4;
    if (!this.transferBuffer || this.transferBuffer.size < bytesNeeded) {
      if (this.transferBuffer) this.transferBuffer.destroy();
      this.transferBuffer = device.createBuffer({
        size: bytesNeeded,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        label: "halo_transfer_buffer"
      });
      this.bindGroupCache.clear();
    }
  }
  writeTransferData(device) {
    const raw = new Uint32Array(this.topologyCache.length * 12);
    for (let i = 0; i < this.topologyCache.length; i++) {
      const t = this.topologyCache[i];
      const b = i * 12;
      raw[b + 0] = t.srcBase;
      raw[b + 1] = t.dstBase;
      raw[b + 2] = t.stride;
      raw[b + 3] = t.lx;
      raw[b + 4] = t.ly;
      raw[b + 5] = t.lz;
      raw[b + 6] = t.numSlots;
      raw[b + 7] = t.axis;
      raw[b + 8] = t.srcPos;
      raw[b + 9] = t.dstPos;
      raw[b + 10] = t.size1;
      raw[b + 11] = t.size2;
    }
    device.queue.writeBuffer(this.transferBuffer, 0, raw);
  }
  getOrCreateBindGroup(device, pipeline, buffer, uniformBuffer, usesAtomics) {
    const key = `${pipeline.label}_${buffer.gpuBuffer.size}_${uniformBuffer.size}_${this.transferBuffer?.size}_${usesAtomics}`;
    let bg = this.bindGroupCache.get(key);
    if (bg) return bg;
    const entries = [
      { binding: 0, resource: { buffer: buffer.gpuBuffer } },
      { binding: 2, resource: { buffer: this.transferBuffer } },
      { binding: 4, resource: { buffer: uniformBuffer } }
    ];
    if (usesAtomics && buffer.gpuAtomicBuffer) {
      entries.push({ binding: 1, resource: { buffer: buffer.gpuAtomicBuffer } });
    }
    bg = device.createBindGroup({ layout: pipeline.getBindGroupLayout(0), entries });
    this.bindGroupCache.set(key, bg);
    return bg;
  }
  destroy() {
    if (this.transferBuffer) this.transferBuffer.destroy();
    this.bindGroupCache.clear();
    this.topologyCache = [];
  }
};

// src/mechanics/Reduction.ts
var Reduction = class {
  forceResultsBuffer;
  forceResultsStaging;
  bindGroupCache = /* @__PURE__ */ new Map();
  constructor() {
  }
  /**
   * Executes a reduction rule across all chunks and resolves results to the CPU.
   */
  async reduce(device, vGrid, buffer, parityManager, pipelineCache, stagingManager, getWgslHeader, source, numResults = 1, precisionScale = 1e9, workgroupSize) {
    this.ensureBuffers(device);
    device.queue.writeBuffer(this.forceResultsBuffer, 0, new Int32Array(4).fill(0));
    const metadata = await pipelineCache.getPipeline(
      device,
      "Reduction",
      source,
      getWgslHeader,
      "main",
      true,
      true,
      workgroupSize
    );
    stagingManager.ensureBuffers(device);
    const faceMappings = vGrid.dataContract.getFaceMappings();
    stagingManager.updateStaging(0, [{ type: "Reduction" }], faceMappings, { "p7": precisionScale });
    device.queue.writeBuffer(stagingManager.uniformBuffer, 0, stagingManager.stagingBuffer.buffer);
    const encoder = device.createCommandEncoder({ label: "mechanics_reduction_encoder" });
    const pass = encoder.beginComputePass();
    pass.setPipeline(metadata.pipeline);
    const dispatchMetadata = stagingManager.getMetadata();
    const bytesPerChunk = stagingManager.getBytesPerChunkAligned();
    const wgSize = workgroupSize || { x: 16, y: 16, z: 1 };
    const globalSize = vGrid.dataContract.calculateGlobalBytes();
    for (let i = 0; i < dispatchMetadata.length; i++) {
      const meta = dispatchMetadata[i];
      const bg = this.getOrCreateBindGroup(device, metadata, buffer, stagingManager, meta, bytesPerChunk, globalSize);
      pass.setBindGroup(0, bg);
      const dim = meta.vChunk.localDimensions;
      pass.dispatchWorkgroups(
        Math.ceil(dim.nx / wgSize.x),
        Math.ceil(dim.ny / wgSize.y),
        Math.ceil((dim.nz || 1) / wgSize.z)
      );
    }
    pass.end();
    encoder.copyBufferToBuffer(this.forceResultsBuffer, 0, this.forceResultsStaging, 0, 16);
    device.queue.submit([encoder.finish()]);
    return this.resolveStagingData(numResults, precisionScale);
  }
  ensureBuffers(device) {
    if (!this.forceResultsBuffer) {
      this.forceResultsBuffer = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
        label: "reduction_results_gpu"
      });
      this.forceResultsStaging = device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        label: "reduction_results_staging"
      });
    }
  }
  getOrCreateBindGroup(device, pipelineMeta, buffer, staging, meta, stride, globalSize) {
    const key = `${pipelineMeta.pipeline.label}_${meta.uniformOffset}_${meta.dataOffset}_${stride}_${buffer.gpuBuffer.size}_${globalSize}`;
    let bg = this.bindGroupCache.get(key);
    if (bg) return bg;
    const entries = [
      { binding: 0, resource: { buffer: buffer.gpuBuffer, offset: meta.dataOffset, size: meta.dataSize } },
      { binding: 4, resource: { buffer: staging.uniformBuffer, offset: meta.uniformOffset, size: stride } },
      { binding: 1, resource: { buffer: this.forceResultsBuffer } }
    ];
    if (pipelineMeta.usesGlobals && buffer.gpuGlobalBuffer) {
      entries.push({
        binding: 3,
        resource: { buffer: buffer.gpuGlobalBuffer, offset: 0, size: Math.max(globalSize, 16) }
      });
    }
    bg = device.createBindGroup({ layout: pipelineMeta.pipeline.getBindGroupLayout(0), entries });
    this.bindGroupCache.set(key, bg);
    return bg;
  }
  async resolveStagingData(numResults, scale) {
    await this.forceResultsStaging.mapAsync(GPUMapMode.READ);
    const mapped = new Int32Array(this.forceResultsStaging.getMappedRange());
    const out = [];
    for (let i = 0; i < numResults; i++) out.push(mapped[i] / scale);
    this.forceResultsStaging.unmap();
    return out;
  }
  destroy() {
    if (this.forceResultsBuffer) this.forceResultsBuffer.destroy();
    if (this.forceResultsStaging) this.forceResultsStaging.destroy();
    this.bindGroupCache.clear();
  }
};

// src/gpu/GpuErrorMapper.ts
var GpuErrorMapper = class {
  /**
   * Translates a GPUDevice validation error into a structured diagnostic.
   */
  static mapValidationError(err) {
    const msg = err.message;
    if (msg.includes("multiple of")) {
      return `[Binding Error] Unaligned buffer offset: multiples of ${this.extractAlignment(msg)} required.`;
    }
    if (msg.includes("out of bounds")) {
      return `[Memory Violation] Buffer access out of bounds relative to MasterBuffer.`;
    }
    if (msg.includes("destroyed")) {
      return `[Resource Error] Attempted use of destroyed GPU resource.`;
    }
    return `[GPU Validation Error] ${msg}`;
  }
  /**
   * Formats WGSL compilation messages with source context.
   */
  static formatShaderError(ruleType, source, info) {
    const errors = info.messages.filter((m) => m.type === "error");
    if (errors.length === 0) return "";
    const lines = source.split("\n");
    let report = `[Shader Diagnostic] Validation failed for kernel: ${ruleType}
`;
    for (const err of errors) {
      const lineIdx = err.lineNum - 1;
      const snippet = lines[lineIdx] ? `
> ${err.lineNum} | ${lines[lineIdx].trim()}` : "";
      report += `
Error at line ${err.lineNum}, pos ${err.linePos}: ${err.message}${snippet}
`;
    }
    return report;
  }
  static extractAlignment(msg) {
    const match = msg.match(/multiple of (\d+)/);
    return match ? match[1] : "hardware limit";
  }
};

// src/gpu/WgslHasher.ts
var WgslHasher = class {
  /**
   * Cleans WGSL source to generate a structural signature.
   * Removes comments, normalizes whitespace and trims.
   */
  static getStructuralSignature(wgsl) {
    return wgsl.replace(/\/\*[\s\S]*?\*\//gm, "").replace(/([^\\:]|^)\/\/.*$/gm, "$1").replace(/\s+/g, " ").trim();
  }
  /**
   * Computes a 32-bit integer hash from a string.
   */
  static computeHash(str) {
    let hash = 0;
    for (let i = 0; i < str.length; i++) {
      const char = str.charCodeAt(i);
      hash = (hash << 5) - hash + char;
      hash |= 0;
    }
    return hash;
  }
};

// src/compiler/PipelineCache.ts
var PipelineCache = class {
  pipelines = /* @__PURE__ */ new Map();
  pending = /* @__PURE__ */ new Map();
  currentDevice;
  constructor() {
  }
  /**
   * Retrieves or creates a compute pipeline for the given WGSL source.
   */
  async getPipeline(device, ruleType, source, getWgslHeader, entryPoint = "main", usesAtomics, usesGlobals, workgroupSize) {
    if (this.currentDevice !== device) {
      this.currentDevice = device;
      this.clear();
    }
    const headerResult = getWgslHeader(ruleType, source, usesAtomics, usesGlobals);
    const structuralSignature = WgslHasher.getStructuralSignature(headerResult.code + "\n" + source);
    const hash = WgslHasher.computeHash(structuralSignature);
    const wgKey = workgroupSize ? `${workgroupSize.x}-${workgroupSize.y}-${workgroupSize.z}` : "default";
    const cacheKey = `${ruleType}_${hash}_${entryPoint}_${wgKey}`;
    let cached = this.pipelines.get(cacheKey);
    if (cached) return cached;
    let inflight = this.pending.get(cacheKey);
    if (inflight) return inflight;
    const compilation = (async () => {
      const combinedSource = headerResult.code + "\n" + source;
      const shaderModule = device.createShaderModule({
        code: combinedSource,
        label: `shader_${ruleType}`
      });
      const constants = {};
      if (workgroupSize) {
        constants["HYPERCUBE_WG_X"] = workgroupSize.x;
        constants["HYPERCUBE_WG_Y"] = workgroupSize.y;
        constants["HYPERCUBE_WG_Z"] = workgroupSize.z;
      }
      if (typeof shaderModule.getCompilationInfo === "function") {
        const info = await shaderModule.getCompilationInfo();
        if (info.messages.some((m) => m.type === "error")) {
          const diagnostic = GpuErrorMapper.formatShaderError(ruleType, combinedSource, info);
          throw new Error(diagnostic);
        }
      }
      const p = await device.createComputePipelineAsync({
        compute: {
          module: shaderModule,
          entryPoint,
          constants
        },
        layout: "auto",
        label: `pipeline_${ruleType}`
      });
      const metadata = {
        pipeline: p,
        usesAtomics: headerResult.usesAtomics,
        usesGlobals: headerResult.usesGlobals
      };
      this.pipelines.set(cacheKey, metadata);
      this.pending.delete(cacheKey);
      return metadata;
    })();
    this.pending.set(cacheKey, compilation);
    return compilation;
  }
  clear() {
    this.pipelines.clear();
    this.pending.clear();
  }
};

// src/infrastructure/wgsl/WgslComposer.ts
var WgslComposer = class {
  blocks = [];
  /**
   * Appends or replaces a code block in the current composition queue.
   */
  add(block) {
    const idx = this.blocks.findIndex((b) => b.id === block.id);
    if (idx >= 0) this.blocks[idx] = block;
    else this.blocks.push(block);
    return this;
  }
  /**
   * Renders the complete WGSL source header.
   */
  render() {
    return this.blocks.map((b) => b.code).join("\n\n").trim();
  }
};

// src/infrastructure/wgsl/WgslBlocks.ts
var WgslConstantsBlock = class {
  id = "constants";
  code;
  constructor(x = 8, y = 8, z = 1) {
    this.code = `override HYPERCUBE_WG_X: u32 = ${x}u;
override HYPERCUBE_WG_Y: u32 = ${y}u;
override HYPERCUBE_WG_Z: u32 = ${z}u;`;
  }
};
var WgslResourceBlock = class {
  id = "resources";
  lines = [];
  constructor(usesAtomics, usesGlobals, globalAtomic = false) {
    this.add(0, 0, "storage, read_write", "array<f32>", "main_pipe");
    this.add(0, 4, "uniform", "Uniforms", "uniforms");
    if (usesAtomics) {
      this.add(0, 1, "storage, read_write", "array<atomic<i32>>", "sync_pipe");
    }
    if (usesGlobals) {
      const type = globalAtomic ? "array<atomic<i32>>" : "array<f32>";
      this.add(0, 3, "storage, read_write", type, "control_pipe");
    }
  }
  add(g, b, s, t, name) {
    this.lines.push(`@group(${g}) @binding(${b}) var<${s}> ${name}: ${t};`);
  }
  get code() {
    return this.lines.join("\n");
  }
};
var WgslAccessorBlock = class {
  id = "accessors";
  code;
  constructor(faces, is3D) {
    const sig = is3D ? `x: u32, y: u32, z: u32` : `x: u32, y: u32`;
    const indexCall = is3D ? `getIndex3D(x, y, z)` : `getIndex(x, y)`;
    const lines = [];
    const suffixes = ["Now", "Next", "Old", "Base"];
    faces.forEach((f) => {
      const isAtomic = f.type?.startsWith("atomic");
      const comp = f.numComponents || 1;
      for (let sIdx = 0; sIdx < f.numSlots; sIdx++) {
        const s = suffixes[sIdx];
        const ptrIdx = `uniforms.faces[${f.pointerOffset + sIdx}u]`;
        const fullPtr = `${ptrIdx} * uniforms.strideFace + ${indexCall}`;
        if (isAtomic) {
          lines.push(`fn read_${f.name}_${s}(${sig}) -> f32 { return bitcast<f32>(atomicLoad(&sync_pipe[${fullPtr}])); }`);
          lines.push(`fn atomicAdd_${f.name}_${s}(${sig}, val: f32) { atomicAdd(&sync_pipe[${fullPtr}], i32(val)); }`);
        } else if (comp > 1) {
          const offset = `(${ptrIdx} + d) * uniforms.strideFace + ${indexCall}`;
          lines.push(`fn read_${f.name}_${s}(${sig}, d: u32) -> f32 { return main_pipe[${offset}]; }`);
          lines.push(`fn write_${f.name}_${s}(${sig}, d: u32, val: f32) { main_pipe[${offset}] = val; }`);
        } else {
          lines.push(`fn read_${f.name}_${s}(${sig}) -> f32 { return main_pipe[${fullPtr}]; }`);
          lines.push(`fn write_${f.name}_${s}(${sig}, val: f32) { main_pipe[${fullPtr}] = val; }`);
        }
      }
    });
    this.code = lines.join("\n");
  }
};
var WgslAtomicBlock = class {
  id = "atomics";
  code;
  constructor(hasF32AtomicsField, hasF32AtomicsGlobal) {
    let h = "";
    if (hasF32AtomicsField) {
      h += `fn _hypercube_atomicAddF32(idx: u32, val: f32) {
    var old_val = atomicLoad(&sync_pipe[idx]);
    loop {
        let new_val = bitcast<i32>(bitcast<f32>(old_val) + val);
        let res = atomicCompareExchangeWeak(&sync_pipe[idx], old_val, new_val);
        if (res.exchanged) { break; }
        old_val = res.old_value;
    }
}

`;
    }
    if (hasF32AtomicsGlobal) {
      h += `fn _hypercube_atomicAddF32_global(idx: u32, val: f32) {
    var old_val = atomicLoad(&control_pipe[idx]);
    loop {
        let new_val = bitcast<i32>(bitcast<f32>(old_val) + val);
        let res = atomicCompareExchangeWeak(&control_pipe[idx], old_val, new_val);
        if (res.exchanged) { break; }
        old_val = res.old_value;
    }
}
`;
    }
    this.code = h.trim();
  }
};
var WgslGlobalBlock = class {
  id = "globals_macros";
  code;
  constructor(globals) {
    let byteOffset = 0;
    const lines = [];
    globals.forEach((g) => {
      const idx = byteOffset / 4;
      const isAtomic = g.type.startsWith("atomic");
      const isAtomicF32 = g.type === "atomic_f32";
      if (isAtomic) {
        lines.push(`fn read_global_${g.name}(d: u32) -> f32 { return bitcast<f32>(atomicLoad(&control_pipe[${idx}u + d])); }`);
        if (isAtomicF32) {
          lines.push(`fn atomicAdd_global_${g.name}(d: u32, val: f32) { _hypercube_atomicAddF32_global(${idx}u + d, val); }`);
        } else {
          lines.push(`fn atomicAdd_global_${g.name}(d: u32, val: f32) { atomicAdd(&control_pipe[${idx}u + d], i32(val)); }`);
        }
      } else {
        lines.push(`fn read_global_${g.name}(d: u32) -> f32 { return control_pipe[${idx}u + d]; }`);
        lines.push(`fn write_global_${g.name}(d: u32, val: f32) { control_pipe[${idx}u + d] = val; }`);
      }
      byteOffset += (g.count || 1) * 4;
    });
    this.code = lines.join("\n");
  }
};

// src/infrastructure/wgsl/WgslAudit.ts
import { WgslReflect } from "wgsl_reflect";
var WgslAudit = class {
  /**
   * Performs a structural audit on the provided WGSL code.
   * Validates binding uniqueness and struct connectivity.
   */
  static audit(code) {
    const errors = [];
    const warnings = [];
    let reflect;
    try {
      if (!code.includes("struct Uniforms")) {
        errors.push("Missing 'Uniforms' struct definition.");
      }
      if (/@workgroup_size\s*\(\s*\d+/.test(code)) {
        errors.push("Hardcoded @workgroup_size detected. Use @workgroup_size(HYPERCUBE_WG_X, HYPERCUBE_WG_Y, HYPERCUBE_WG_Z)");
      }
      reflect = new WgslReflect(code);
      const bindings = reflect.storage;
      const seenBindings = /* @__PURE__ */ new Set();
      for (const b of bindings) {
        const key = `${b.group}_${b.binding}`;
        if (seenBindings.has(key)) {
          errors.push(`Binding collision at group(${b.group}) binding(${b.binding}) for '${b.name}'.`);
        }
        seenBindings.add(key);
      }
      if (!seenBindings.has("0_0")) warnings.push("Binding 0_0 ('data' buffer) undefined.");
      if (!seenBindings.has("0_4")) warnings.push("Binding 0_4 ('uniforms' buffer) undefined.");
    } catch (e) {
      errors.push(`Reflection Parser Error: ${e.message}`);
      reflect = null;
    }
    return {
      valid: errors.length === 0,
      errors,
      warnings,
      reflect
    };
  }
};

// src/compiler/WgslGenerator.ts
var WgslGenerator = class {
  static detectRequirements(kernelSource) {
    const isDiscovery = kernelSource === "";
    const globRegex = /\b(?!global_invocation_id)\w*global\w*\b|globals\[|atomicAdd_global/;
    const atomRegex = /\batomic(?!Add_global)\w*\b|dataAtomic/;
    return {
      usesGlobals: isDiscovery || globRegex.test(kernelSource),
      usesAtomics: isDiscovery || atomRegex.test(kernelSource)
    };
  }
  static getHeader(mode, faces = [], layout, globals = [], usesAtomicsManual, usesGlobalsManual, paramNames = [], workgroupSize = { x: 8, y: 8, z: 1 }, is3DManual, debug = false) {
    const composer = new WgslComposer();
    const safeFaces = Array.isArray(faces) ? faces : [];
    const safeGlobals = Array.isArray(globals) ? globals : [];
    const is3D = is3DManual ?? (mode.toLowerCase().includes("3d") || safeFaces.some((f) => f.type === "tensor3D" || f.numComponents === 27 || /^[uvw].*z$/i.test(f.name)));
    const usesAtomics = usesAtomicsManual ?? safeFaces.some((f) => f.type?.startsWith("atomic"));
    const usesGlobals = usesGlobalsManual ?? (safeGlobals.length > 0 && mode !== "Reduction");
    const hasAtomicsInGlobals = safeGlobals.some((g) => g.type?.startsWith("atomic"));
    const hasAtomicF32Field = safeFaces.some((f) => f.type === "atomic_f32") && usesAtomics;
    const hasAtomicF32Global = safeGlobals.some((g) => g.type === "atomic_f32") && usesGlobals;
    composer.add(new WgslConstantsBlock(workgroupSize.x, workgroupSize.y, workgroupSize.z));
    composer.add(new WgslResourceBlock(usesAtomics, usesGlobals, hasAtomicsInGlobals));
    composer.add({ id: "structs", code: layout.structWGSL });
    composer.add(new WgslAtomicBlock(hasAtomicF32Field, hasAtomicF32Global));
    if (paramNames.length > 0) {
      composer.add(this.getParamsBlock(paramNames, layout));
    }
    composer.add(this.getIndexingBlock());
    const faceMappings = safeFaces.map((f) => ({
      name: f.name,
      type: f.type || "f32",
      pointerOffset: f.pointerOffset,
      numSlots: f.numSlots,
      numComponents: f.numComponents
    }));
    composer.add(new WgslAccessorBlock(faceMappings, is3D));
    if (safeGlobals.length > 0 && usesGlobals) {
      const globalMappings = safeGlobals.map((g) => ({
        name: g.name,
        type: g.type,
        pointerOffset: 0,
        numSlots: 1,
        count: g.count
      }));
      composer.add(new WgslGlobalBlock(globalMappings));
    }
    const code = composer.render();
    if (debug) {
      const audit = WgslAudit.audit(code);
      if (!audit.valid) {
        throw new Error(`[WGSL Header Error] ${audit.errors.join("\n")}`);
      }
    }
    return {
      code,
      usesAtomics,
      usesGlobals,
      toString() {
        return this.code;
      }
    };
  }
  static getParamsBlock(names, layout) {
    let h = `struct SimulationParams {
`;
    const count = layout.PARAMS_COUNT;
    names.slice(0, count).forEach((name) => {
      if (name) h += `    ${name}: f32,
`;
    });
    h += `};

fn get_params() -> SimulationParams {
    return SimulationParams(
`;
    const m = [];
    for (let i = 0; i < Math.min(names.length, count); i++) {
      if (names[i]) m.push(`        uniforms.params[${i}u]`);
    }
    if (m.length > 0) {
      h += m.join(",\n") + "\n    );\n}";
    } else {
      h += `    );
}`;
    }
    return { id: "params", code: h };
  }
  static getIndexingBlock() {
    const dimensions = `fn getPhysicalNx() -> u32 { return uniforms.nx + uniforms.ghosts * 2u; }
fn getPhysicalNy() -> u32 { return uniforms.ny + uniforms.ghosts * 2u; }`;
    const index2D = `fn getIndex(x: u32, y: u32) -> u32 {
    return (y + uniforms.ghosts) * uniforms.strideRow + (x + uniforms.ghosts);
}`;
    const index3D = `fn getIndex3D(x: u32, y: u32, z: u32) -> u32 {
    return (z + uniforms.ghosts) * (uniforms.strideRow * uniforms.physicalNy) + (y + uniforms.ghosts) * uniforms.strideRow + (x + uniforms.ghosts);
}`;
    return { id: "indexing", code: dimensions + "\n\n" + index2D + "\n\n" + index3D };
  }
};

// src/core/GpuDispatcher.ts
var GpuDispatcher = class _GpuDispatcher {
  constructor(vGrid, buffer, mapper, parityManager, contextOrDevice) {
    this.vGrid = vGrid;
    this.buffer = buffer;
    this.mapper = mapper;
    this.parityManager = parityManager;
    const isContext = contextOrDevice.device !== void 0;
    if (isContext) {
      const context = contextOrDevice;
      this.device = context.device;
      this.debug = context.debug || false;
    } else {
      this.device = contextOrDevice;
    }
    if (!this.device) throw new Error("GPUDevice required");
    this.pipelineCache = new PipelineCache();
    this.calculateWorkgroupLimits();
  }
  /** Hardware-specific heuristics for workgroup sizing. */
  static WORKGROUP_STRATEGY = {
    SAFE: { x: 8, y: 8, z: 1 },
    DESKTOP_2D: 32,
    MOBILE_2D: 16,
    DESKTOP_3D_Z: 16,
    MOBILE_3D_Z: 4
  };
  device;
  pipelineCache;
  haloExchange = new HaloExchange();
  reductionPass = new Reduction();
  lastKernelsHash = "";
  /** Flag to clear the global workspace if atomic operations are involved. */
  needsGlobalClear = false;
  /** Optimized hardware workgroup dimensions for the current GPU limits. */
  workgroupSize = { ..._GpuDispatcher.WORKGROUP_STRATEGY.SAFE };
  debug = false;
  /**
   * Returns the list of semantic parameter names defined in the current simulation.
   */
  getRequiredParamNames() {
    return this.mapper.getRequiredParamNames();
  }
  get dataContract() {
    return this.vGrid.dataContract;
  }
  /**
   * Executes a atomic simulation cycle.
   * Sequences: uniform staging, global memory clearing (if required), 
   * kernel dispatch per rule, and multi-chunk halo exchange.
   * @param t Simulation time coordinate.
   * @param kernels WGSL kernel repository.
   * @param overrides Transient parameter overrides.
   * @param encoder Optional command encoder for external pass injection.
   */
  async dispatch(t = 0, kernels, overrides, encoder) {
    const commandEncoder = encoder || this.device.createCommandEncoder({ label: "dispatch_encoder" });
    const rules = await this.prepareEnvironment(t, kernels, overrides);
    this.handleGlobalBufferClear(commandEncoder);
    await this.executeComputeChain(commandEncoder, kernels, rules);
    await this.executeHaloExchange(kernels, commandEncoder);
    if (!encoder) this.device.queue.submit([commandEncoder.finish()]);
    return commandEncoder;
  }
  /**
   * Executes a global reduction pass.
   * Synchronizes intermediate results from GPU storage to host-mapped staging.
   */
  async reduce(name, source, results = 1, scale = 1e9) {
    return this.reductionPass.reduce(
      this.device,
      this.vGrid,
      this.buffer,
      this.parityManager,
      this.pipelineCache,
      this.mapper.staging,
      this.getWgslHeader.bind(this),
      source,
      results,
      scale,
      this.workgroupSize
    );
  }
  /**
   * Executes a one-off kernel on the current buffer state.
   */
  async dispatchOneShot(source, name, overrides) {
    await this.prepareEnvironment(0, { [name]: source }, overrides);
    const pipeline = await this.getPipeline(name, source, "main", true, true);
    const encoder = this.device.createCommandEncoder({ label: `oneshot_${name}` });
    this.recordPassExecution(encoder, pipeline, 0);
    this.device.queue.submit([encoder.finish()]);
  }
  /**
   * Resolves workgroup dimensions based on device limits and grid topology.
   * Prioritizes occupancy based on maxComputeInvocationsPerWorkgroup.
   */
  calculateWorkgroupLimits() {
    const limits = this.device.limits;
    const maxInvocs = limits.maxComputeInvocationsPerWorkgroup || 256;
    const is3D = this.dataContract.requirements.is3D;
    const strat = _GpuDispatcher.WORKGROUP_STRATEGY;
    if (is3D) {
      this.workgroupSize = {
        x: strat.SAFE.x,
        y: strat.SAFE.y,
        z: maxInvocs >= 1024 ? strat.DESKTOP_3D_Z : strat.MOBILE_3D_Z
      };
    } else {
      const optimal = maxInvocs >= 1024 && limits.maxComputeWorkgroupSizeX >= strat.DESKTOP_2D ? strat.DESKTOP_2D : strat.MOBILE_2D;
      this.workgroupSize = { x: optimal, y: optimal, z: 1 };
    }
  }
  /**
   * Primes the staging buffer and invalidates caches if kernels have changed.
   */
  lastActiveRules = [];
  async prepareEnvironment(t, kernels, overrides) {
    const currentHash = Object.entries(kernels).map(([k, v]) => `${k}:${this.normalizeWgsl(v)}`).join("|");
    const kernelsChanged = currentHash !== this.lastKernelsHash;
    const faceMappings = this.dataContract.getFaceMappings();
    const rules = this.dataContract.rules;
    this.mapper.sync(t, rules, faceMappings, overrides);
    if (kernelsChanged) {
      this.invalidateActiveMetadata();
      this.lastKernelsHash = currentHash;
      this.lastActiveRules = await this.prepareKernels(kernels);
    }
    this.mapper.setRules(this.lastActiveRules);
    return this.lastActiveRules;
  }
  handleGlobalBufferClear(encoder) {
    if (this.needsGlobalClear && this.buffer.gpuGlobalBuffer) {
      encoder.clearBuffer(this.buffer.gpuGlobalBuffer);
    }
  }
  /**
   * Loops through registered rules and dispatches compute passes across all chunks.
   */
  async executeComputeChain(encoder, kernels, rules) {
    for (let rIdx = 0; rIdx < rules.length; rIdx++) {
      const rule = rules[rIdx];
      this.recordPassExecution(encoder, rule, rIdx);
    }
  }
  /**
   * Records a compute pass for a specific pipeline across all virtual chunks.
   */
  recordPassExecution(encoder, pipeline, ruleIndex) {
    const pass = encoder.beginComputePass({ label: `pass_${pipeline.pipeline.label || "unnamed"}` });
    pass.setPipeline(pipeline.pipeline);
    for (const vChunk of this.vGrid.chunks) {
      const bindGroup = this.mapper.resolve(vChunk, ruleIndex);
      pass.setBindGroup(0, bindGroup);
      const dim = vChunk.localDimensions;
      pass.dispatchWorkgroups(
        Math.ceil(dim.nx / this.workgroupSize.x),
        Math.ceil(dim.ny / this.workgroupSize.y),
        Math.ceil((dim.nz || 1) / this.workgroupSize.z)
      );
    }
    pass.end();
  }
  async executeHaloExchange(kernels, encoder) {
    if (this.vGrid.chunks.length > 1 && kernels["HaloExchange"]) {
      await this.haloExchange.execute(
        this.device,
        this.vGrid,
        this.buffer,
        this.mapper.getUniformBuffer(),
        this.mapper.getMetadata(),
        this.pipelineCache,
        this.getWgslHeader.bind(this),
        kernels,
        encoder,
        this.workgroupSize
      );
    }
  }
  /**
   * Pre-compiles kernels into the pipeline cache.
   */
  /**
   * Normalizes WGSL code for stable hashing (ignoring whitespace and comments).
   */
  normalizeWgsl(code) {
    return code.replace(/\/\/.*$/gm, "").replace(/\/\*[\s\S]*?\*\//g, "").replace(/\s+/g, " ").trim();
  }
  async prepareKernels(kernels) {
    const rules = this.dataContract.rules;
    const promises = Object.entries(kernels).map(async ([type, src]) => {
      const rule = rules.find((r) => r.type === type);
      if (rule) {
        return this.getPipeline(rule.type, src, rule.entryPoint || "main", rule.usesAtomics, rule.usesGlobals);
      } else if (type === "HaloExchange") {
        return this.getPipeline(type, src, "main", false, false);
      } else {
        return this.getPipeline(type, src);
      }
    });
    return Promise.all(promises);
  }
  /**
   * Resolves a WGSL pipeline, automatically generating headers if required.
   */
  async getPipeline(type, source, entryPoint = "main", usesAtomics, usesGlobals) {
    return this.pipelineCache.getPipeline(
      this.device,
      type,
      source,
      (t, s, ua, ug) => this.getWgslHeader(t, s, ua, ug),
      entryPoint,
      usesAtomics,
      usesGlobals,
      this.workgroupSize
    );
  }
  /**
   * Generates a WGSL header specialized for the current engine state.
   */
  getWgslHeader(ruleType, source = "", usesAtomics, usesGlobals) {
    const faces = this.dataContract.getFaceMappings();
    const globals = this.dataContract.getGlobalMappings();
    const layout = this.mapper.getLayout();
    const params = this.mapper.getRequiredParamNames();
    const reqs = source ? WgslGenerator.detectRequirements(source) : { usesAtomics: false, usesGlobals: false };
    return WgslGenerator.getHeader(
      ruleType,
      faces,
      layout,
      globals,
      usesAtomics !== void 0 ? usesAtomics : reqs.usesAtomics ? true : void 0,
      usesGlobals !== void 0 ? usesGlobals : reqs.usesGlobals ? true : void 0,
      params,
      this.workgroupSize,
      this.dataContract.requirements.is3D,
      this.debug
    );
  }
  precomputeDispatchFlags() {
    const globals = this.dataContract.getGlobalMappings();
    this.needsGlobalClear = globals.length > 0 && globals.some((g) => g.type.startsWith("atomic"));
  }
  /**
   * Clears internal caches via the mapper.
   */
  invalidateActiveMetadata() {
    this.mapper.invalidate();
  }
  destroy() {
    this.mapper.invalidate();
    this.reductionPass.destroy();
    this.haloExchange.destroy();
    this.pipelineCache.clear();
  }
};

// src/infrastructure/ParityManager.ts
var ParityManager = class {
  constructor(dataContract) {
    this.dataContract = dataContract;
    this.updateCache();
    this.trace();
  }
  currentTick = 0;
  faceIndexCache = /* @__PURE__ */ new Map();
  history = [];
  maxHistory = 100;
  increment() {
    this.currentTick++;
    this.updateCache();
    this.trace();
  }
  trace() {
    const entry = {
      tick: this.currentTick,
      faces: Object.fromEntries(this.faceIndexCache.entries())
    };
    this.history.push(entry);
    if (this.history.length > this.maxHistory) {
      this.history.shift();
    }
  }
  getHistory() {
    return this.history;
  }
  getFaceIndices(faceName) {
    const indices = this.faceIndexCache.get(faceName);
    if (!indices) {
      throw new Error(`ParityManager: Face '${faceName}' not found.`);
    }
    return indices;
  }
  updateCache() {
    const mappings = this.dataContract.getFaceMappings();
    for (const m of mappings) {
      const numSlots = m.numSlots || 1;
      if (numSlots > 1) {
        const tick = this.currentTick % numSlots;
        const nowSlot = tick;
        const nextSlot = (tick + 1) % numSlots;
        const oldSlot = (tick - 1 + numSlots) % numSlots;
        const comp = m.numComponents || 1;
        this.faceIndexCache.set(m.name, {
          base: m.physicalOffset,
          read: m.physicalOffset + nowSlot * comp,
          write: m.physicalOffset + nextSlot * comp,
          old: m.physicalOffset + oldSlot * comp,
          slotRead: nowSlot,
          slotWrite: nextSlot,
          slotOld: oldSlot
        });
      } else {
        this.faceIndexCache.set(m.name, {
          base: m.physicalOffset,
          read: m.physicalOffset,
          write: m.physicalOffset,
          old: m.physicalOffset,
          slotRead: 0,
          slotWrite: 0,
          slotOld: 0
        });
      }
    }
  }
};

// src/core/GpuIoSubsystem.ts
var GpuIoSubsystem = class _GpuIoSubsystem {
  constructor(vGrid, buffer, dispatcher, parityManager) {
    this.vGrid = vGrid;
    this.buffer = buffer;
    this.dispatcher = dispatcher;
    this.parityManager = parityManager;
  }
  bufferPool = /* @__PURE__ */ new Map();
  static MAX_SAFE_INT32_REDUCE = 2e9;
  static DEFAULT_PRECISION_SCALE = 1e9;
  /**
   * Internal semantic access to the primary chunk.
   */
  get main() {
    const id = this.vGrid.chunks[0]?.id || ChunkId.FIRST;
    return this.buffer.getChunk(id);
  }
  /**
   * Validates that a face exists in the simulation contract.
   */
  validateFace(name) {
    if (!this.vGrid.dataContract.getFace(name)) {
      throw new Error(`[GpuIo] Unknown face: '${name}'.`);
    }
  }
  /**
   * Validates that a chunk exists in the virtual grid.
   */
  validateChunk(id) {
    const chunks = this.vGrid.chunks || [];
    if (chunks.length === 0) {
      throw new Error("vGrid.chunks is strictly mandatory and cannot be empty");
    }
    const chunk = chunks.find((c) => c.id === id);
    if (!chunk) {
      throw new Error(`[GpuIo] Unknown chunk ID: '${id}'.`);
    }
    return chunk;
  }
  /**
   * Injects packed data into a specific face/chunk's read slot and syncs to GPU.
   */
  injectData(faceName, data, chunkId = ChunkId.FIRST) {
    this.validateFace(faceName);
    this.validateChunk(chunkId);
    const parity = this.parityManager.getFaceIndices(faceName).read;
    this.buffer.setFaceData(chunkId, faceName, data, false, parity);
    this.buffer.syncToDevice();
  }
  /**
   * Low-level setter for raw physical partitions.
   */
  writeFaceRaw(chunkId, faceName, data, fillAllPingPong = false, parity) {
    this.validateFace(faceName);
    this.validateChunk(chunkId);
    this.buffer.setFaceData(chunkId, faceName, data, fillAllPingPong, parity);
  }
  /**
   * Low-level getter for raw physical partitions.
   */
  readFaceRaw(chunkId, faceName, parity) {
    this.validateFace(faceName);
    this.validateChunk(chunkId);
    return this.buffer.getFaceData(chunkId, faceName, parity);
  }
  /**
   * High-level reader: syncs to host and extracts inner data.
   */
  async readFace(faceName, parity) {
    this.validateFace(faceName);
    const resolvedParity = parity !== void 0 ? parity : this.parityManager.getFaceIndices(faceName).read;
    await this.buffer.syncFacesToHost([faceName]);
    const chunk = this.main;
    const fullData = this.buffer.getFaceData(chunk.id, faceName, resolvedParity);
    const { nx, ny } = this.vGrid.dimensions;
    if (fullData.length < nx * ny) {
      return fullData;
    }
    return this.readInnerFace(chunk.id, faceName, resolvedParity);
  }
  /**
   * Returns logical "inner" data (without ghosts or row strides).
   */
  readInnerFace(chunkId, faceName, parity) {
    this.validateFace(faceName);
    const vChunk = this.validateChunk(chunkId);
    const resolvedParity = parity !== void 0 ? parity : this.parityManager.getFaceIndices(faceName).read;
    const ghosts = this.vGrid.dataContract.requirements.ghosts || 0;
    const fullData = this.buffer.getFaceData(chunkId, faceName, resolvedParity);
    if (ghosts === 0) return fullData;
    const { nx, ny, nz } = vChunk.localDimensions;
    const realNz = nz || 1;
    const poolKey = `${chunkId}:${faceName}:${resolvedParity}:${nx}:${ny}:${realNz}`;
    let innerData = this.bufferPool.get(poolKey);
    if (!innerData || innerData.length !== nx * ny * realNz) {
      innerData = new Float32Array(nx * ny * realNz);
      this.bufferPool.set(poolKey, innerData);
    }
    const context = this.buffer.layout.getMappingContext(chunkId);
    return LogicalPartitionMapper.extractInner(fullData, context, innerData);
  }
  /**
   * Writes logical "inner" data back to the physical physical buffer.
   */
  writeInnerFace(chunkId, faceName, data, parity) {
    this.validateFace(faceName);
    const resolvedParity = parity !== void 0 ? parity : this.parityManager.getFaceIndices(faceName).write;
    const fullData = this.buffer.getFaceData(chunkId, faceName, resolvedParity);
    const vChunk = this.validateChunk(chunkId);
    const { nx, ny, nz } = vChunk.localDimensions;
    const realNz = nz || 1;
    if (data.length !== nx * ny * realNz) {
      throw new Error(`[GpuIo] writeInnerFace: Data length mismatch. Expected ${nx * ny * realNz}, got ${data.length}`);
    }
    const context = this.buffer.layout.getMappingContext(chunkId);
    LogicalPartitionMapper.injectInner(data, fullData, context);
  }
  /**
   * Reads a global buffer or mapped global variable.
   */
  async readGlobal(name) {
    if (name === "raw") {
      return new Float32Array(this.buffer.rawGlobalBuffer);
    }
    return await this.buffer.readGlobalData(name);
  }
  /**
   * Performs a reduction kernel on a field and returns the scaled result.
   */
  async reduceField(faceName, source) {
    this.validateFace(faceName);
    const { nx, ny, nz } = this.vGrid.dimensions;
    const totalCells = nx * ny * (nz || 1);
    const safeScale = Math.floor(_GpuIoSubsystem.MAX_SAFE_INT32_REDUCE / (totalCells * 2));
    const precisionScale = Math.max(1, Math.min(_GpuIoSubsystem.DEFAULT_PRECISION_SCALE, safeScale));
    const results = await this.dispatcher.reduce("Reduction", source, 1, precisionScale);
    return results[0];
  }
  /**
   * Returns diagnostic stats for a field (min, max, avg, hasNaN).
   */
  async getFieldStats(faceName, chunkId = ChunkId.FIRST) {
    const data = await this.readFace(faceName);
    let min = Infinity;
    let max = -Infinity;
    let sum = 0;
    let hasNaN = false;
    for (let i = 0; i < data.length; i++) {
      const v = data[i];
      if (isNaN(v)) {
        hasNaN = true;
        continue;
      }
      if (v < min) min = v;
      if (v > max) max = v;
      sum += v;
    }
    return {
      min: min === Infinity ? 0 : min,
      max: max === -Infinity ? 0 : max,
      avg: sum / data.length,
      hasNaN
    };
  }
  /**
   * Syncs all host memory to GPU.
   */
  syncToDevice() {
    this.buffer.syncToDevice();
  }
  /**
   * Syncs GPU memory to host.
   */
  async syncToHost() {
    await this.buffer.syncToHost();
  }
  /**
   * Clears internal buffer pools.
   */
  clearPool() {
    this.bufferPool.clear();
  }
};

// src/core/SimulationModel.ts
var SimulationModel = class {
  constructor(dataContract) {
    this.dataContract = dataContract;
  }
  params = /* @__PURE__ */ new Map();
  invariants = [];
  /**
   * Registers a physical parameter with metadata.
   */
  registerParam(param) {
    this.params.set(param.name, param);
  }
  /**
   * Updates a parameter's value with automatic clamping based on metadata.
   * @returns True if the value was changed and is now dirty.
   */
  setParam(name, value) {
    const p = this.params.get(name);
    if (!p) return false;
    let finalValue = value;
    if (p.min !== void 0) finalValue = Math.max(p.min, finalValue);
    if (p.max !== void 0) finalValue = Math.min(p.max, finalValue);
    if (p.value !== finalValue) {
      p.value = finalValue;
      p.isDirty = true;
      return true;
    }
    return false;
  }
  getParam(name) {
    return this.params.get(name);
  }
  getAllParams() {
    return Array.from(this.params.values());
  }
  /**
   * Registers a global invariant rule to be checked periodically.
   */
  addInvariant(rule) {
    this.invariants.push(rule);
  }
  getInvariants() {
    return this.invariants;
  }
  /**
   * Technical validation of the current descriptor state.
   */
  validate() {
    const warnings = [];
    return { valid: true, warnings };
  }
};

// src/core/GpuParamSubsystem.ts
var GpuParamSubsystem = class {
  constructor(dataContract, dispatcher, initialValues = {}) {
    this.dispatcher = dispatcher;
    this.model = new SimulationModel(dataContract);
    this.initialize(initialValues);
    this.proxy = new Proxy(this.persistentOverrides, {
      get: (target, prop) => {
        if (prop === "set") {
          return (name, value) => {
            this.set(name, value);
            return this.proxy;
          };
        }
        return target[prop];
      },
      set: (target, prop, value) => {
        this.set(prop, value);
        return true;
      }
    });
  }
  model;
  persistentOverrides = {};
  proxy;
  initialize(initialValues) {
    const paramNames = this.dispatcher.getRequiredParamNames();
    paramNames.forEach((name) => {
      const val = initialValues[name] || 0;
      this.model.registerParam({ name, value: val });
      this.persistentOverrides[name] = val;
    });
  }
  /**
   * Updates a parameter in both the semantic model and the flat override storage.
   */
  set(name, value) {
    const nameStr = name;
    const changed = this.model.setParam(nameStr, value);
    if (changed) {
      const p = this.model.getParam(nameStr);
      if (p) {
        this.persistentOverrides[name] = p.value;
      }
    }
  }
  /**
   * Returns the raw parameter object for GPU dispatching.
   */
  getValues() {
    return this.persistentOverrides;
  }
  /**
   * Access to the semantic model for UI or auditing.
   */
  get semanticModel() {
    return this.model;
  }
  /**
   * Manually synchronizes current parameters to the GPU storage.
   */
  async sync(overrides = {}) {
    const values = { ...this.getValues(), ...overrides };
    await this.dispatcher.dispatch(0, {}, values);
  }
};

// src/core/GpuEngine.ts
var GpuEngine = class {
  constructor(vGrid, buffer, dispatcher, parityManager, context) {
    this.vGrid = vGrid;
    this.buffer = buffer;
    this.dispatcher = dispatcher;
    this.parityManager = parityManager;
    this.context = context;
    if (!context || !context.isInitialized) {
      throw new Error("[GpuEngine] GPU Context must be initialized.");
    }
    this.io = new GpuIoSubsystem(this.vGrid, this.buffer, this.dispatcher, this.parityManager);
    this.paramManager = new GpuParamSubsystem(this.vGrid.dataContract, this.dispatcher, this.vGrid.config?.params || {});
    this.params = this.paramManager.proxy;
  }
  registeredKernels = {};
  compilationPending = null;
  auditLock = Promise.resolve();
  io;
  paramManager;
  params;
  /**
   * @deprecated Use engine.paramManager.semanticModel
   */
  get model() {
    return this.paramManager.semanticModel;
  }
  get isMock() {
    return this.context.isMock;
  }
  async use(kernels) {
    this.registeredKernels = { ...this.registeredKernels, ...kernels };
    this.dispatcher.invalidateActiveMetadata();
    this.compilationPending = this.executeWithAudit(async () => {
      await this.dispatcher.prepareKernels(this.registeredKernels);
      this.dispatcher.precomputeDispatchFlags();
    });
    await this.compilationPending;
  }
  async step(paramsOrCount = 1, kernels) {
    if (this.compilationPending) {
      await this.compilationPending;
    }
    await this.executeWithAudit(async () => {
      const activeKernels = kernels || this.registeredKernels;
      if (Object.keys(activeKernels).length === 0) {
        throw new Error("GpuEngine: No kernels registered.");
      }
      const baseValues = this.paramManager.getValues();
      if (typeof paramsOrCount === "number") {
        for (let i = 0; i < paramsOrCount; i++) {
          await this.dispatcher.dispatch(this.parityManager.currentTick, activeKernels, baseValues);
          this.parityManager.increment();
        }
      } else {
        const mergedParams = { ...baseValues, ...paramsOrCount };
        await this.dispatcher.dispatch(this.parityManager.currentTick, activeKernels, mergedParams);
        this.parityManager.increment();
      }
    });
  }
  async executeTransient(name, source, overrides) {
    await this.executeWithAudit(async () => {
      const header = this.dispatcher.getWgslHeader(name, source);
      const combined = header.code + source;
      await this.dispatcher.dispatchOneShot(combined, name, overrides);
    });
  }
  /**
   * Manually synchronizes parameters to the GPU without advancing the simulation tick.
   */
  destroy() {
    this.buffer.destroy();
    this.dispatcher.destroy();
    this.io.clearPool();
  }
  async ready() {
  }
  async executeWithAudit(fn) {
    if (!this.context.debug) {
      await fn();
      return;
    }
    const previousLock = this.auditLock;
    let resolveLock;
    this.auditLock = new Promise((r) => resolveLock = r);
    await previousLock;
    let errorPromise = null;
    try {
      const device = this.context.device;
      const hasErrorScope = typeof device.pushErrorScope === "function";
      if (hasErrorScope) device.pushErrorScope("validation");
      try {
        await fn();
      } finally {
        if (hasErrorScope) {
          errorPromise = device.popErrorScope();
        }
      }
    } finally {
      resolveLock();
    }
    if (errorPromise) {
      const error = await errorPromise;
      if (error) {
        const diagnostic = GpuErrorMapper.mapValidationError(error);
        throw new Error(diagnostic);
      }
    }
  }
};

// src/gpu/HypercubeGPUContext.ts
function ensureGlobalEnums() {
  if (typeof globalThis !== "undefined") {
    const g = globalThis;
    if (!g.GPUBufferUsage) {
      g.GPUBufferUsage = {
        MAP_READ: 1,
        MAP_WRITE: 2,
        COPY_SRC: 4,
        COPY_DST: 8,
        INDEX: 16,
        VERTEX: 32,
        UNIFORM: 64,
        STORAGE: 128,
        INDIRECT: 256,
        QUERY_RESOLVE: 512
      };
    }
    if (!g.GPUMapMode) {
      g.GPUMapMode = { READ: 1, WRITE: 2 };
    }
    if (!g.GPUShaderStage) {
      g.GPUShaderStage = { VERTEX: 1, FRAGMENT: 2, COMPUTE: 4 };
    }
  }
}
ensureGlobalEnums();
var HypercubeGPUContext = class {
  _device = null;
  _adapter = null;
  _isMock = false;
  _debug = false;
  constructor() {
  }
  get isMock() {
    return this._isMock;
  }
  get debug() {
    return this._debug;
  }
  get device() {
    if (!this._device) {
      if (typeof process !== "undefined" && process.env.NODE_ENV === "test") {
        this.initAutoMock();
        return this._device;
      }
      throw new Error("[HypercubeGPUContext] WebGPU device not initialized. Call initialize() first.");
    }
    return this._device;
  }
  get adapter() {
    if (!this._adapter) throw new Error("[HypercubeGPUContext] Adapter not initialized.");
    return this._adapter;
  }
  get limits() {
    return this.device.limits;
  }
  get isInitialized() {
    return this._device !== null;
  }
  /**
   * Initializes the GPU context (Browser or Mock).
   */
  async initialize(mockDevice, debug = false) {
    this._debug = debug;
    if (mockDevice) {
      this._device = mockDevice;
      this._isMock = true;
      return;
    }
    if (typeof navigator === "undefined" || !navigator.gpu) {
      if (typeof process !== "undefined" && process.env.NODE_ENV === "test") {
        this.initAutoMock();
        return;
      }
      throw new Error("[HypercubeGPUContext] WebGPU not supported in this environment.");
    }
    const adapter = await navigator.gpu.requestAdapter();
    if (!adapter) throw new Error("[HypercubeGPUContext] Failed to get GPUAdapter.");
    this._adapter = adapter;
    this._device = await adapter.requestDevice({
      label: "gpu_context_device",
      requiredLimits: {
        maxStorageBufferBindingSize: 1073741824,
        maxBufferSize: 1073741824
      }
    });
    this._isMock = adapter.isMock === true;
    if (!this._isMock) {
      console.error("gpu_context_ready: hardware");
    } else {
      console.error("gpu_context_ready: mock_adapter");
    }
  }
  initAutoMock() {
    console.error("gpu_context_ready: auto_mock");
    ensureGlobalEnums();
    const bufferStore = /* @__PURE__ */ new Map();
    const mockDevice = {
      createShaderModule: () => ({ label: "mock-shader" }),
      createComputePipeline: () => ({ getBindGroupLayout: () => ({}), label: "mock-pipeline" }),
      createComputePipelineAsync: async () => ({ getBindGroupLayout: () => ({}), label: "mock-pipeline" }),
      createBuffer: (desc) => {
        const buf = {
          destroy: () => {
          },
          size: desc.size,
          getMappedRange: () => bufferStore.get(buf).buffer,
          unmap: () => {
          },
          mapAsync: () => Promise.resolve()
        };
        bufferStore.set(buf, new Uint8Array(desc.size));
        return buf;
      },
      createBindGroup: () => ({ label: "mock-bind-group" }),
      queue: {
        writeBuffer: (buffer, offset, data) => {
          const storage = bufferStore.get(buffer);
          if (storage) {
            const input = data instanceof Uint8Array ? data : new Uint8Array(data.buffer, data.byteOffset, data.byteLength);
            storage.set(input, offset);
          }
        },
        submit: () => {
        },
        onSubmittedWorkDone: () => Promise.resolve()
      },
      limits: { minUniformBufferOffsetAlignment: 256 },
      createCommandEncoder: () => ({
        beginComputePass: () => ({
          setPipeline: () => {
          },
          setBindGroup: () => {
          },
          setWorkgroupCount: () => {
          },
          dispatchWorkgroups: () => {
          },
          end: () => {
          }
        }),
        copyBufferToBuffer: (src, srcOff, dst, dstOff, size) => {
          const s = bufferStore.get(src);
          const d = bufferStore.get(dst);
          if (s && d) {
            d.set(s.subarray(srcOff, srcOff + size), dstOff);
          }
        },
        finish: () => ({ label: "mock-command-buffer" })
      })
    };
    this._device = mockDevice;
    this._isMock = true;
  }
  async createComputePipelineAsync(wgslSource, label = "Compute Pipeline", entryPoint = "main") {
    const shaderModule = this.device.createShaderModule({ code: wgslSource });
    return await this.device.createComputePipelineAsync({
      label,
      layout: "auto",
      compute: { module: shaderModule, entryPoint }
    });
  }
  alignToUniform(size) {
    const alignment = this.device.limits.minUniformBufferOffsetAlignment || 256;
    return Math.ceil(size / alignment) * alignment;
  }
  destroy() {
    this._device?.destroy();
    this._device = null;
    this._adapter = null;
    this._isMock = false;
  }
  /**
   * Helper to load a WGSL kernel from a URL.
   */
  static async loadKernel(url) {
    const response = await fetch(url);
    if (!response.ok) {
      throw new Error(`Failed to load kernel from URL: ${response.statusText}`);
    }
    return response.text();
  }
};

// src/infrastructure/builders/ManifestValidator.ts
var ManifestValidator = class {
  static VALID_TYPES = ["scalar", "vector", "tensor", "tensor3D", "atomic", "atomic_f32"];
  static RESERVED_HYPERCUBE = /* @__PURE__ */ new Set(["uniforms", "data", "dataAtomic", "globals", "HYPERCUBE_WG_X", "HYPERCUBE_WG_Y", "HYPERCUBE_WG_Z"]);
  static IDENTIFIER_REGEX = /^[a-zA-Z_][a-zA-Z0-9_]*$/;
  static validate(manifest) {
    return this.audit(manifest);
  }
  static audit(manifest) {
    const errors = [];
    this.auditTopology(manifest, errors);
    this.auditLexicon(manifest, errors);
    this.auditConnectivity(manifest, errors);
    this.auditParams(manifest, errors);
    this.auditHardwareLimits(manifest, errors);
    return {
      valid: errors.length === 0,
      errors
    };
  }
  static auditTopology(manifest, errors) {
    if (!manifest.engine) errors.push("[audit] [topology] missing engine name.");
    if (manifest.dimensions) {
      const d = manifest.dimensions;
      if (d.nx <= 0) errors.push(`[audit] [topology] invalid dimension nx: ${d.nx}.`);
      if (d.ny <= 0) errors.push(`[audit] [topology] invalid dimension ny: ${d.ny}.`);
      if (d.nz !== void 0 && d.nz <= 0) errors.push(`[audit] [topology] invalid dimension nz: ${d.nz}.`);
    }
  }
  static auditLexicon(manifest, errors) {
    const faces = manifest.faces || [];
    const globals = manifest.globals || [];
    const wgslKeywords = ["let", "var", "fn", "type", "struct", "array", "f32", "i32", "u32", "vec2", "vec3", "vec4", "bool", "atomic"];
    const checkName = (name, type, idx) => {
      if (!name) {
        errors.push(`[audit] [lexicon] missing ${type} name at index ${idx}.`);
        return;
      }
      if (!this.IDENTIFIER_REGEX.test(name)) {
        errors.push(`[audit] [lexicon] invalid nomenclature for ${type} '${name}'. Must be a valid WGSL identifier.`);
      }
      if (this.RESERVED_HYPERCUBE.has(name)) {
        errors.push(`[audit] [lexicon] reserved keyword collision (Hypercube): '${name}'.`);
      }
      if (wgslKeywords.includes(name)) {
        errors.push(`[audit] [lexicon] reserved keyword collision (WGSL): '${name}'.`);
      }
    };
    faces.forEach((f, idx) => checkName(f.name, "face", idx));
    globals.forEach((g, idx) => checkName(g.name, "global", idx));
  }
  static auditConnectivity(manifest, errors) {
    const faces = manifest.faces || [];
    const rules = manifest.rules || [];
    const activeFaceNames = /* @__PURE__ */ new Set();
    faces.forEach((f) => {
      if (!f.name) return;
      if (activeFaceNames.has(f.name)) {
        errors.push(`[audit] [connectivity] duplicate face name detected: '${f.name}'.`);
      }
      activeFaceNames.add(f.name);
      if (!f.type) errors.push(`[audit] [connectivity] missing type for face '${f.name}'.`);
      else if (f.type && !this.VALID_TYPES.includes(f.type)) {
        errors.push(`[audit] [connectivity] invalid type '${f.type}' for face '${f.name}'.`);
      }
    });
    rules.forEach((r, idx) => {
      const rFaces = r.faces || [];
      rFaces.forEach((rf) => {
        if (!activeFaceNames.has(rf)) {
          errors.push(`[audit] [connectivity] rule referencing non-existent face: '${rf}' at rule index ${idx}.`);
        }
      });
    });
  }
  static auditParams(manifest, errors) {
    const params = manifest.config?.params || {};
    for (const [name, p] of Object.entries(params)) {
      if (typeof p === "object" && p !== null) {
        const param = p;
        if (param.min !== void 0 && param.max !== void 0 && param.min > param.max) {
          errors.push(`[audit] [params] invalid range for parameter '${name}': min (${param.min}) > max (${param.max}).`);
        }
        if (param.value !== void 0 && param.min !== void 0 && param.value < param.min) {
          errors.push(`[audit] [params] parameter '${name}' initial value (${param.value}) is below min (${param.min}).`);
        }
        if (param.value !== void 0 && param.max !== void 0 && param.value > param.max) {
          errors.push(`[audit] [params] parameter '${name}' initial value (${param.value}) is above max (${param.max}).`);
        }
      }
    }
  }
  static auditHardwareLimits(manifest, errors) {
    const faces = manifest.faces || [];
    if (faces.length > 16) {
      errors.push(`[audit] [hardware] hardware limit exceeded: max 16 faces allowed, found ${faces.length}.`);
    }
    const globals = manifest.globals || [];
    globals.forEach((g) => {
      if (g.name && (!g.count || g.count <= 0)) {
        errors.push(`[audit] [hardware] missing or invalid count for global '${g.name}'.`);
      }
    });
  }
};

// src/topology/TopologyResolver.ts
var TopologyResolver = class {
  resolve(vChunk, chunkLayout, globalBoundaries) {
    const topology = {
      leftRole: 0,
      rightRole: 0,
      topRole: 0,
      bottomRole: 0,
      frontRole: 0,
      backRole: 0
    };
    const faces = ["left", "right", "top", "bottom", "front", "back"];
    for (const face of faces) {
      const joint = vChunk.joints.find((j) => j.face === face);
      let role = 0;
      if (joint) {
        role = joint.role === "joint" ? 1 /* CONTINUITY */ : this.mapRoleToID(joint.role);
      } else {
        const boundaries = globalBoundaries;
        const boundarySide = boundaries[face] || globalBoundaries.all || { role: "wall" };
        role = this.mapRoleToID(boundarySide.role);
      }
      switch (face) {
        case "left":
          topology.leftRole = role;
          break;
        case "right":
          topology.rightRole = role;
          break;
        case "top":
          topology.topRole = role;
          break;
        case "bottom":
          topology.bottomRole = role;
          break;
        case "front":
          topology.frontRole = role;
          break;
        case "back":
          topology.backRole = role;
          break;
      }
    }
    return topology;
  }
  mapRoleToID(role) {
    switch (role) {
      case "wall":
        return 2 /* WALL */;
      case "inflow":
        return 3 /* INFLOW */;
      case "outflow":
        return 4 /* OUTFLOW */;
      case "periodic":
        return 1 /* CONTINUITY */;
      case "joint":
        return 1 /* CONTINUITY */;
      case "symmetry":
        return 5 /* SYMMETRY */;
      case "absorbing":
        return 6 /* ABSORBING */;
      case "dirichlet":
        return 8 /* DIRICHLET */;
      case "neumann":
        return 9 /* NEUMANN */;
      case "clamped":
        return 7 /* CLAMPED */;
      case "moving_wall":
        return 10 /* MOVING_WALL */;
      default:
        return 2 /* WALL */;
    }
  }
};

// src/binding/UniformLayout.ts
function createUniformLayout(paramsCount, facesCount, objectsCount) {
  const PARAMS_START = 8;
  const FACES_START = PARAMS_START + paramsCount;
  const rolesStart = FACES_START + facesCount;
  const OBJECTS_START = rolesStart + 8;
  return {
    NX: 0,
    NY: 1,
    STRIDE_ROW: 2,
    PHYSICAL_NY: 3,
    T: 4,
    TICK: 5,
    STRIDE_FACE: 6,
    NUM_FACES: 7,
    PARAMS_START,
    PARAMS_COUNT: paramsCount,
    FACES_START,
    FACES_COUNT: facesCount,
    LEFT_ROLE: rolesStart,
    RIGHT_ROLE: rolesStart + 1,
    TOP_ROLE: rolesStart + 2,
    BOTTOM_ROLE: rolesStart + 3,
    FRONT_ROLE: rolesStart + 4,
    BACK_ROLE: rolesStart + 5,
    GHOSTS: rolesStart + 6,
    RESERVED: rolesStart + 7,
    OBJECTS_START,
    OBJECTS_COUNT: objectsCount,
    OBJECT_SIZE: 8,
    structWGSL: generateUniformsStructWGSL(paramsCount, facesCount, objectsCount)
  };
}
function generateUniformsStructWGSL(paramsCount, facesCount, objectsCount) {
  return `
struct GpuObject {
    pos: vec2<f32>,
    dim: vec2<f32>,
    prop: vec4<f32>
};

struct Uniforms {
    nx: u32,
    ny: u32,
    strideRow: u32,
    physicalNy: u32,
    t: f32,
    tick: u32,
    strideFace: u32,
    numFaces: u32,
    params: array<f32, ${paramsCount}>,
    faces: array<u32, ${facesCount}>,
    leftRole: u32,
    rightRole: u32,
    topRole: u32,
    bottomRole: u32,
    frontRole: u32,
    backRole: u32,
    ghosts: u32,
    reserved: u32,
    objects: array<GpuObject, ${objectsCount}>
};
`;
}

// src/binding/UniformStaging.ts
var UniformStaging = class {
  constructor(vGrid, buffer, parityManager, context) {
    this.vGrid = vGrid;
    this.buffer = buffer;
    this.parityManager = parityManager;
    const hardwareAlignment = 256;
    if (this.vGrid.config && this.vGrid.config.params) {
      this.paramNames = Object.keys(this.vGrid.config.params);
    }
    const paramsCount = Math.max(this.paramNames.length, 8);
    const facesCount = Math.max(this.vGrid.dataContract.getFaceMappings().length, 16);
    const objectsCount = Math.max((this.vGrid.config.objects || []).length, 4);
    this.layout = createUniformLayout(paramsCount, facesCount, objectsCount);
    const structIndicesCount = this.layout.OBJECTS_START + this.layout.OBJECTS_COUNT * this.layout.OBJECT_SIZE;
    const structBytes = structIndicesCount * 4;
    this.bytesPerChunkAligned = Math.max(hardwareAlignment, Math.ceil(structBytes / 256) * 256);
    this.refreshMetadata();
  }
  uniformBuffer;
  stagingBuffer;
  f32View;
  dispatchMetadata = [];
  bytesPerChunkAligned = 0;
  topologyResolver = new TopologyResolver();
  paramNames = [];
  layout;
  refreshMetadata() {
    const maxRules = this.vGrid.config?.maxRules || 8;
    this.dispatchMetadata = this.vGrid.chunks.map((vChunk, i) => {
      const gid = vChunk.y * this.vGrid.chunkLayout.x + vChunk.x;
      const physicalShift = this.buffer.layout.basePhysicalOffset * this.buffer.layout.strideFace * 4;
      return {
        vChunk,
        uniformOffset: i * maxRules * this.bytesPerChunkAligned,
        dataOffset: gid * this.buffer.layout.strideChunkStandard * 4 + physicalShift,
        dataSize: this.buffer.layout.strideChunkStandard * 4,
        globalIdx: gid,
        topology: this.topologyResolver.resolve(vChunk, this.vGrid.chunkLayout, this.vGrid.config.boundaries)
      };
    });
    const totalUniformSize = this.vGrid.chunks.length * maxRules * this.bytesPerChunkAligned;
    if (!this.stagingBuffer || this.stagingBuffer.byteLength < totalUniformSize) {
      this.stagingBuffer = new Uint32Array(totalUniformSize / 4);
      this.f32View = new Float32Array(this.stagingBuffer.buffer);
    }
  }
  getMetadata() {
    return this.dispatchMetadata;
  }
  ensureBuffers(device) {
    const maxRules = this.vGrid.config?.maxRules || 8;
    const totalUniformSize = this.vGrid.chunks.length * maxRules * this.bytesPerChunkAligned;
    if (!this.uniformBuffer || this.uniformBuffer.size < totalUniformSize) {
      if (this.uniformBuffer) this.uniformBuffer.destroy();
      this.uniformBuffer = device.createBuffer({
        size: totalUniformSize,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
        label: "binding_uniform_buffer"
      });
    }
  }
  updateStaging(t, rules, faceMappings, overrides) {
    const u32Data = this.stagingBuffer;
    const f32Data = this.f32View;
    const maxRules = this.vGrid.config?.maxRules || 8;
    const strideFace = this.buffer.strideFace;
    const ghosts = this.vGrid.dataContract?.requirements?.ghosts ?? 0;
    const layout = this.layout;
    for (let rIdx = 0; rIdx < rules.length; rIdx++) {
      const scheme = rules[rIdx];
      for (let i = 0; i < this.dispatchMetadata.length; i++) {
        const meta = this.dispatchMetadata[i];
        const base = (i * maxRules + rIdx) * (this.bytesPerChunkAligned / 4);
        const dim = meta.vChunk.localDimensions;
        const layoutStrideRow = this.buffer.layout?.strideRow || dim.nx + ghosts * 2;
        const layoutPhysicalNy = dim.ny + ghosts * 2;
        u32Data[base + layout.NX] = dim.nx;
        u32Data[base + layout.NY] = dim.ny;
        u32Data[base + layout.STRIDE_ROW] = layoutStrideRow;
        u32Data[base + layout.PHYSICAL_NY] = Math.floor(layoutPhysicalNy);
        f32Data[base + layout.T] = t;
        u32Data[base + layout.TICK] = this.parityManager.currentTick;
        u32Data[base + layout.STRIDE_FACE] = strideFace;
        u32Data[base + layout.NUM_FACES] = faceMappings.length;
        const configParams = this.vGrid.config.params || {};
        for (let p = 0; p < layout.PARAMS_COUNT; p++) {
          const genericKey = `p${p}`;
          const semanticKey = this.paramNames[p];
          let val = 0;
          if (overrides && semanticKey && overrides[semanticKey] !== void 0) val = overrides[semanticKey];
          else if (overrides && overrides[genericKey] !== void 0) val = overrides[genericKey];
          else if (scheme.params) {
            if (semanticKey && scheme.params[semanticKey] !== void 0) val = scheme.params[semanticKey];
            else if (scheme.params[genericKey] !== void 0) val = scheme.params[genericKey];
            else if (semanticKey) val = configParams[semanticKey];
          } else if (semanticKey) val = configParams[semanticKey];
          f32Data[base + layout.PARAMS_START + p] = typeof val === "number" ? val : 0;
        }
        for (let fIdx = 0; fIdx < layout.FACES_COUNT; fIdx++) {
          u32Data[base + layout.FACES_START + fIdx] = 0;
        }
        for (let fIdx = 0; fIdx < Math.min(faceMappings.length, layout.FACES_COUNT); fIdx++) {
          const fm = faceMappings[fIdx];
          const r = this.parityManager.getFaceIndices(fm.name);
          const slotBase = layout.FACES_START + fm.pointerOffset;
          const slots = [r.read, r.write, r.old, r.base];
          for (let s = 0; s < Math.min(fm.numSlots, 4); s++) {
            u32Data[base + slotBase + s] = slots[s];
          }
        }
        const topo = meta.topology;
        u32Data[base + layout.LEFT_ROLE] = topo.leftRole;
        u32Data[base + layout.RIGHT_ROLE] = topo.rightRole;
        u32Data[base + layout.TOP_ROLE] = topo.topRole;
        u32Data[base + layout.BOTTOM_ROLE] = topo.bottomRole;
        u32Data[base + layout.FRONT_ROLE] = topo.frontRole;
        u32Data[base + layout.BACK_ROLE] = topo.backRole;
        u32Data[base + layout.GHOSTS] = ghosts;
        const objects = this.vGrid.config.objects || [];
        for (let objIdx = 0; objIdx < layout.OBJECTS_COUNT; objIdx++) {
          const oBase = base + layout.OBJECTS_START + objIdx * layout.OBJECT_SIZE;
          if (objIdx < objects.length) {
            const obj = objects[objIdx];
            f32Data[oBase + 0] = obj.position.x;
            f32Data[oBase + 1] = obj.position.y;
            f32Data[oBase + 2] = obj.dimensions.w;
            f32Data[oBase + 3] = obj.dimensions.h;
            f32Data[oBase + 4] = obj.properties.isObstacle || 0;
            f32Data[oBase + 5] = obj.properties.isSmoke || 0;
            f32Data[oBase + 6] = obj.properties.p2 || 0;
            f32Data[oBase + 7] = obj.properties.p3 || 0;
          } else {
            for (let j = 0; j < 8; j++) f32Data[oBase + j] = 0;
          }
        }
      }
    }
  }
  getBytesPerChunkAligned() {
    return this.bytesPerChunkAligned;
  }
  getLayout() {
    return this.layout;
  }
  destroy() {
    if (this.uniformBuffer) this.uniformBuffer.destroy();
  }
};

// src/binding/TopologicalMapper.ts
var TopologicalMapper = class {
  constructor(device, buffer, staging) {
    this.device = device;
    this.buffer = buffer;
    this.staging = staging;
    this.refreshMetadata();
  }
  bindGroupMatrix = [];
  rules = [];
  metadata = [];
  globalBindGroup = null;
  bytesPerChunkAligned = 0;
  /**
   * Refreshes the local cache of physical metadata.
   */
  refreshMetadata() {
    this.metadata = this.staging.getMetadata();
    this.bytesPerChunkAligned = this.staging.getBytesPerChunkAligned();
  }
  /**
   * @inheritdoc
   */
  sync(t, rules, faceMappings, overrides) {
    this.staging.ensureBuffers(this.device);
    this.staging.updateStaging(t, rules, faceMappings, overrides);
    this.device.queue.writeBuffer(this.staging.uniformBuffer, 0, this.staging.stagingBuffer.buffer);
  }
  /**
   * @inheritdoc
   */
  setRules(rules) {
    this.rules = rules;
  }
  /**
   * @inheritdoc
   */
  resolve(chunk, ruleIndex) {
    if (!this.bindGroupMatrix[ruleIndex]) {
      this.bindGroupMatrix[ruleIndex] = [];
    }
    let bg = this.bindGroupMatrix[ruleIndex][chunk.uid];
    if (bg) return bg;
    return this.createBindGroup(chunk, ruleIndex);
  }
  /**
   * @inheritdoc
   */
  getUniformBuffer() {
    return this.staging.uniformBuffer;
  }
  /**
   * @inheritdoc
   */
  getMetadata() {
    return this.staging.getMetadata();
  }
  /**
   * @inheritdoc
   */
  getStagingBuffer() {
    return this.staging.stagingBuffer;
  }
  /**
   * @inheritdoc
   */
  getRequiredParamNames() {
    return this.staging.paramNames;
  }
  /**
   * @inheritdoc
   */
  getLayout() {
    return this.staging.getLayout();
  }
  /**
   * @inheritdoc
   */
  resolveGlobal() {
    if (this.globalBindGroup) return this.globalBindGroup;
    if (!this.rules[0]) {
      throw new Error("resolveGlobal requires at least one rule to be set to resolve layout.");
    }
    const entries = [];
    if (this.buffer.gpuGlobalBuffer) {
      entries.push({
        binding: 3,
        // Moved to slot 3 for Pipe 3 (Global)
        resource: {
          buffer: this.buffer.gpuGlobalBuffer,
          offset: this.buffer.globalOffset,
          size: this.buffer.globalBufferSize
        }
      });
    }
    this.globalBindGroup = this.device.createBindGroup({
      layout: this.rules[0].pipeline.getBindGroupLayout(0),
      entries
    });
    return this.globalBindGroup;
  }
  /**
   * @inheritdoc
   */
  invalidate() {
    this.bindGroupMatrix = [];
    this.globalBindGroup = null;
    this.refreshMetadata();
  }
  createBindGroup(vChunk, ruleIndex) {
    const pipeline = this.rules[ruleIndex];
    if (!pipeline) throw new Error(`Pipeline for rule index ${ruleIndex} not found in Mapper.`);
    const chunk = this.metadata[vChunk.uid];
    if (!chunk) throw new Error(`Physical metadata for chunk uid ${vChunk.uid} not found.`);
    const ruleOffset = ruleIndex * this.bytesPerChunkAligned;
    const dataOffset = this.buffer.byteOffset + chunk.dataOffset;
    const uniformOffset = chunk.uniformOffset + ruleOffset;
    const entries = [
      { binding: 0, resource: { buffer: this.buffer.gpuBuffer, offset: dataOffset, size: chunk.dataSize } },
      { binding: 4, resource: { buffer: this.staging.uniformBuffer, offset: uniformOffset, size: this.bytesPerChunkAligned } }
    ];
    if (pipeline.usesAtomics && this.buffer.gpuAtomicBuffer) {
      const atomicSize = chunk.dataSize;
      entries.push({
        binding: 1,
        resource: { buffer: this.buffer.gpuAtomicBuffer, offset: this.buffer.atomicOffset + chunk.dataOffset, size: atomicSize }
      });
    }
    if (pipeline.usesGlobals && this.buffer.gpuGlobalBuffer) {
      entries.push({
        binding: 3,
        resource: {
          buffer: this.buffer.gpuGlobalBuffer,
          offset: this.buffer.globalOffset,
          size: this.buffer.globalBufferSize
        }
      });
    }
    const bg = this.device.createBindGroup({
      layout: pipeline.pipeline.getBindGroupLayout(0),
      entries
    });
    this.bindGroupMatrix[ruleIndex][vChunk.uid] = bg;
    return bg;
  }
};

// src/core/GpuCoreFactory.ts
var GpuCoreFactory = class {
  async build(config, engine, externalContext, sharedOptions, basePhysicalOffset = 0) {
    const audit = ManifestValidator.audit(config);
    if (!audit.valid) {
      const msg = `[FATAL] Manifest Audit failed for '${config.engine || "unknown"}':
 - ${audit.errors.join("\n - ")}`;
      console.error(msg);
      throw new Error(msg);
    }
    const context = externalContext || new HypercubeGPUContext();
    if (!context.isInitialized) {
      await context.initialize();
    }
    const vGrid = new VirtualGrid(config, engine);
    const parityManager = new ParityManager(vGrid.dataContract);
    const buffer = new MasterBuffer(
      vGrid,
      parityManager,
      context,
      sharedOptions,
      basePhysicalOffset
    );
    const staging = new UniformStaging(vGrid, buffer, parityManager, context);
    const mapper = new TopologicalMapper(context.device, buffer, staging);
    const dispatcher = new GpuDispatcher(vGrid, buffer, mapper, parityManager, context);
    return new GpuEngine(vGrid, buffer, dispatcher, parityManager, context);
  }
  async loadManifest(url) {
    const res = await fetch(url);
    return res.json();
  }
};

// src/mcp/mcp_server.ts
import * as fs from "node:fs/promises";
import * as path from "node:path";
import { fileURLToPath } from "node:url";
console.log = (...args) => console.error(...args);
console.info = (...args) => console.error(...args);
console.debug = (...args) => console.error(...args);
console.warn = (...args) => console.error(...args);
var originalStdoutWrite = process.stdout.write;
process.stdout.write = function(chunk, encoding, callback) {
  const str = typeof chunk === "string" ? chunk : chunk.toString();
  if (str.trim().startsWith("{")) {
    return originalStdoutWrite.call(process.stdout, chunk, encoding, callback);
  }
  return process.stderr.write(chunk, encoding, callback);
};
var __dirname = path.dirname(fileURLToPath(import.meta.url));
var PROJECT_ROOT = path.join(__dirname, "../../");
var server = new Server(
  { name: "hypercube-simulation", version: "7.2.0" },
  { capabilities: { tools: {} } }
);
var factory = new GpuCoreFactory();
server.setRequestHandler(ListToolsRequestSchema, async () => ({
  tools: [
    {
      name: "ping",
      description: "V\xE9rifie la connectivit\xE9 avec le serveur MCP Hypercube.",
      inputSchema: { type: "object", properties: {} }
    },
    {
      name: "list_kernels",
      description: "Liste les simulations (manifestes) disponibles.",
      inputSchema: { type: "object", properties: {} }
    },
    {
      name: "run_simulation",
      description: "Lance une simulation physique GPU.",
      inputSchema: {
        type: "object",
        properties: {
          manifestPath: { type: "string", description: "Chemin relatif (ex: src/manifests/thermal_diffusion.json)" },
          steps: { type: "number", description: "Nombre de pas de temps" },
          overrides: { type: "object", description: "Optionnel: Param\xE8tres physiques (ex: { 'Ambient': 0.5 })" }
        },
        required: ["manifestPath", "steps"]
      }
    }
  ]
}));
server.setRequestHandler(CallToolRequestSchema, async (request) => {
  const { name, arguments: args } = request.params;
  try {
    if (name === "ping") {
      return { content: [{ type: "text", text: "pong - Hypercube Core READY" }] };
    }
    if (name === "list_kernels") {
      const manifestsDir = path.join(PROJECT_ROOT, "src/manifests");
      const files = await fs.readdir(manifestsDir);
      const manifests = files.filter((f) => f.endsWith(".json"));
      return {
        content: [{ type: "text", text: `Manifestes disponibles :
${manifests.map((m) => `- src/manifests/${m}`).join("\n")}` }]
      };
    }
    if (name === "run_simulation") {
      const { manifestPath, steps, overrides } = args;
      const fullPath = path.join(PROJECT_ROOT, manifestPath);
      const manifestContent = await fs.readFile(fullPath, "utf-8");
      const manifest = JSON.parse(manifestContent);
      const engine = await factory.build(manifest.config, manifest.engine);
      const kernels = {};
      for (const rule of manifest.engine.rules) {
        const kernelFullPath = path.resolve(path.dirname(fullPath), rule.source);
        kernels[rule.type] = await fs.readFile(kernelFullPath, "utf-8");
      }
      await engine.use(kernels);
      await engine.step(steps, overrides);
      const faceName = manifest.engine.faces[0].name;
      const stats = await engine.io.getFieldStats(faceName);
      return {
        content: [{ type: "text", text: `Simulation termin\xE9e (${steps} steps).
Stats [${faceName}]: ${JSON.stringify(stats, null, 2)}` }]
      };
    }
    throw new Error(`Tool unknown: ${name}`);
  } catch (error) {
    console.error(`[MCP Error] ${name}: ${error.stack || error.message}`);
    return {
      content: [{ type: "text", text: `Erreur fatale : ${error.message}` }],
      isError: true
    };
  }
});
var transport = new StdioServerTransport();
server.connect(transport).catch((err) => {
  process.stderr.write(`[MCP Fatal] ${err.message}
`);
  process.exit(1);
});
