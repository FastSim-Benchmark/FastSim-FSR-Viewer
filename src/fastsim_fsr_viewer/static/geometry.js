"use strict";

import { api, getJSON } from "/assets/api.js";

const VERTEX_SHADER = `#version 300 es
layout(location = 0) in vec3 a_position;
layout(location = 1) in vec3 a_normal;
uniform mat4 u_model;
uniform mat4 u_view_projection;
out vec3 v_normal;
void main() {
  vec4 world = u_model * vec4(a_position, 1.0);
  v_normal = mat3(u_model) * a_normal;
  gl_Position = u_view_projection * world;
}`;

const FRAGMENT_SHADER = `#version 300 es
precision highp float;
in vec3 v_normal;
uniform vec3 u_color;
out vec4 out_color;
void main() {
  vec3 normal = normalize(v_normal);
  float key = max(dot(normal, normalize(vec3(0.45, -0.35, 0.82))), 0.0);
  float fill = max(dot(normal, normalize(vec3(-0.6, 0.2, 0.4))), 0.0);
  vec3 color = u_color * (0.24 + key * 0.66 + fill * 0.16);
  out_color = vec4(pow(color, vec3(1.0 / 2.2)), 1.0);
}`;

const PICK_FRAGMENT_SHADER = `#version 300 es
precision highp float;
uniform vec4 u_pick_color;
out vec4 out_color;
void main() {
  out_color = u_pick_color;
}`;

export class GeometryWorkspace {
  constructor({ canvas, status, available, unavailable, onCatalog, onSelect, onSelectionState }) {
    this.canvas = canvas;
    this.status = status;
    this.available = available;
    this.unavailable = unavailable;
    this.summary = null;
    this.index = null;
    this.gl = null;
    this.program = null;
    this.locations = null;
    this.pickProgram = null;
    this.pickLocations = null;
    this.pickFramebuffer = null;
    this.pickTexture = null;
    this.pickDepth = null;
    this.renderables = [];
    this.sharedMeshes = new Map();
    this.transforms = new Map();
    this.loadPromise = null;
    this.frameRequest = 0;
    this.frameSignature = null;
    this.currentFrame = null;
    this.selectedGeometryId = null;
    this.selectedEntityId = null;
    this.hiddenEntityIds = new Set();
    this.isolatedEntityId = null;
    this.onCatalog = typeof onCatalog === "function" ? onCatalog : () => {};
    this.onSelect = typeof onSelect === "function" ? onSelect : () => {};
    this.onSelectionState = typeof onSelectionState === "function" ? onSelectionState : () => {};
    this.target = [0, 0, 0.5];
    this.distance = 5;
    this.yaw = -0.75;
    this.pitch = 0.55;
    this.pointer = null;
    this.canvas.tabIndex = 0;
    this.installControls();
  }

  configure(summary) {
    this.summary = summary;
    const enabled = Boolean(summary?.available);
    this.available.hidden = !enabled;
    this.unavailable.hidden = enabled;
    if (!enabled) this.unavailable.textContent = summary?.message || "3D geometry was not recorded.";
  }

  async activate() {
    if (!this.summary?.available) return;
    if (!this.loadPromise) this.loadPromise = this.load();
    await this.loadPromise;
    this.resize();
    this.draw();
  }

  async load() {
    this.status.textContent = "Loading recorded geometry";
    this.index = await getJSON("/api/v1/geometry/index");
    this.initializeGL();
    const entries = Array.isArray(this.index.entries) ? this.index.entries : [];
    const resources = new Map();
    entries.forEach((entry) => {
      if (entry.resource?.sha256 && !resources.has(entry.resource.sha256))
        resources.set(entry.resource.sha256, entry.resource);
    });
    let loaded = 0;
    await mapLimited([...resources.values()], 16, async (resource) => {
      await this.resourceMesh(resource);
      loaded += 1;
      if (loaded % 64 === 0 || loaded === resources.size)
        this.status.textContent = `Loading geometry ${loaded.toLocaleString()} / ${resources.size.toLocaleString()}`;
    });
    for (const entry of entries) {
      const pose = entry.initial_world_pose;
      if (pose) this.transforms.set(entry.geometry_id, pose);
      const parts = await this.entryMeshes(entry);
      parts.forEach((part) => {
        this.renderables.push({
          color: colorFor(entry.entity_id || entry.geometry_id),
          entry,
          localMatrix: part.localMatrix || identity(),
          mesh: part.mesh,
          pickId: this.renderables.length + 1,
        });
      });
    }
    this.onCatalog(entries);
    this.status.textContent = `${entries.length.toLocaleString()} geometry items`;
    this.fit();
  }

  initializeGL() {
    const gl = this.canvas.getContext("webgl2", { alpha: false, antialias: true });
    if (!gl) throw new Error("This browser does not provide WebGL 2 for the 3D Viewer.");
    const program = gl.createProgram();
    gl.attachShader(program, shader(gl, gl.VERTEX_SHADER, VERTEX_SHADER));
    gl.attachShader(program, shader(gl, gl.FRAGMENT_SHADER, FRAGMENT_SHADER));
    gl.linkProgram(program);
    if (!gl.getProgramParameter(program, gl.LINK_STATUS))
      throw new Error(`3D shader link failed: ${gl.getProgramInfoLog(program)}`);
    const pickProgram = gl.createProgram();
    gl.attachShader(pickProgram, shader(gl, gl.VERTEX_SHADER, VERTEX_SHADER));
    gl.attachShader(pickProgram, shader(gl, gl.FRAGMENT_SHADER, PICK_FRAGMENT_SHADER));
    gl.linkProgram(pickProgram);
    if (!gl.getProgramParameter(pickProgram, gl.LINK_STATUS))
      throw new Error(`3D picking shader link failed: ${gl.getProgramInfoLog(pickProgram)}`);
    this.gl = gl;
    this.program = program;
    this.locations = {
      position: gl.getAttribLocation(program, "a_position"),
      normal: gl.getAttribLocation(program, "a_normal"),
      model: gl.getUniformLocation(program, "u_model"),
      viewProjection: gl.getUniformLocation(program, "u_view_projection"),
      color: gl.getUniformLocation(program, "u_color"),
    };
    this.pickProgram = pickProgram;
    this.pickLocations = {
      position: gl.getAttribLocation(pickProgram, "a_position"),
      model: gl.getUniformLocation(pickProgram, "u_model"),
      viewProjection: gl.getUniformLocation(pickProgram, "u_view_projection"),
      color: gl.getUniformLocation(pickProgram, "u_pick_color"),
    };
    this.pickFramebuffer = gl.createFramebuffer();
    this.pickTexture = gl.createTexture();
    this.pickDepth = gl.createRenderbuffer();
    this.resizePickTarget(this.canvas.width, this.canvas.height);
    gl.enable(gl.DEPTH_TEST);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
  }

  async entryMeshes(entry) {
    if (entry.resource) return [{ mesh: await this.resourceMesh(entry.resource) }];
    const inline = entry.inline;
    if (!inline) return [];
    if (inline.representation === "compound") {
      const values = [];
      for (const part of inline.parts || []) {
        const mesh = primitiveMesh(part.primitive);
        if (!mesh) continue;
        values.push({
          mesh: this.uploadMesh(mesh),
          localMatrix: poseMatrix(part.local_pose, part.scale_xyz || [1, 1, 1]),
        });
      }
      return values;
    }
    const mesh = primitiveMesh(inline);
    return mesh ? [{ mesh: this.uploadMesh(mesh) }] : [];
  }

  async resourceMesh(resource) {
    const key = resource.sha256;
    if (this.sharedMeshes.has(key)) return this.sharedMeshes.get(key);
    const chunks = await Promise.all(
      (resource.chunks || []).map(async (chunk) => {
        const response = await api(`/api/v1/geometry/assets/${encodeURIComponent(chunk.asset_id)}`, {
          cache: "force-cache",
        });
        return new Uint8Array(await response.arrayBuffer());
      }),
    );
    const byteLength = chunks.reduce((total, chunk) => total + chunk.byteLength, 0),
      raw = new Uint8Array(byteLength);
    let offset = 0;
    chunks.forEach((chunk) => {
      raw.set(chunk, offset);
      offset += chunk.byteLength;
    });
    const schema = resource.schema || {},
      vertexCount = schema.vertex_shape?.[0] || 0,
      indexCount = (schema.index_shape?.[0] || 0) * 3,
      vertices = readVertices(raw.buffer, schema.vertex_dtype, vertexCount),
      vertexBytes = vertexCount * 3 * (schema.vertex_dtype === "float64" ? 8 : 4),
      indices = readIndices(raw.buffer, vertexBytes, schema.index_dtype, indexCount),
      mesh = this.uploadMesh({ vertices, indices });
    this.sharedMeshes.set(key, mesh);
    return mesh;
  }

  uploadMesh({ vertices, indices }) {
    const gl = this.gl,
      normals = normalsFor(vertices, indices),
      vao = gl.createVertexArray();
    gl.bindVertexArray(vao);
    const position = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, position);
    gl.bufferData(gl.ARRAY_BUFFER, vertices, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(this.locations.position);
    gl.vertexAttribPointer(this.locations.position, 3, gl.FLOAT, false, 0, 0);
    const normal = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, normal);
    gl.bufferData(gl.ARRAY_BUFFER, normals, gl.STATIC_DRAW);
    gl.enableVertexAttribArray(this.locations.normal);
    gl.vertexAttribPointer(this.locations.normal, 3, gl.FLOAT, false, 0, 0);
    const index = gl.createBuffer();
    gl.bindBuffer(gl.ELEMENT_ARRAY_BUFFER, index);
    gl.bufferData(gl.ELEMENT_ARRAY_BUFFER, indices, gl.STATIC_DRAW);
    gl.bindVertexArray(null);
    return { count: indices.length, vao, vertices };
  }

  async update(generation, tick) {
    if (!this.summary?.available || !this.index || !Number.isInteger(generation) || !Number.isInteger(tick)) return;
    const signature = `${generation}/${tick}`;
    if (signature === this.frameSignature) return;
    const request = ++this.frameRequest,
      frame = await getJSON(`/api/v1/geometry/frame?generation=${generation}&tick=${tick}`);
    if (request !== this.frameRequest) return;
    (frame.transforms || []).forEach((item) => this.transforms.set(item.geometry_id, {
      quat_xyzw: item.orientation_xyzw,
      xyz_m: item.position_m,
    }));
    this.currentFrame = frame;
    this.frameSignature = signature;
    this.status.textContent = `${this.renderables.length.toLocaleString()} geometry items · tick ${frame.sim_tick}`;
    this.draw();
    const selection = this.selectionState();
    if (selection) this.onSelectionState(selection);
  }

  fit() {
    this.frameRenderables(this.renderables.filter(({ entry }) => this.isVisible(entry)));
  }

  frameRenderables(renderables, minDistance = 1) {
    if (!renderables.length) return false;
    const low = [Infinity, Infinity, Infinity],
      high = [-Infinity, -Infinity, -Infinity];
    renderables.forEach(({ entry, mesh, localMatrix }) => {
      const pose = this.transforms.get(entry.geometry_id) || entry.initial_world_pose,
        model = multiply(poseMatrix(pose, entry.scale_xyz || [1, 1, 1]), localMatrix),
        vertices = mesh.vertices,
        stride = Math.max(3, Math.floor(vertices.length / 3000) * 3);
      for (let index = 0; index < vertices.length; index += stride) {
        const point = transformPoint(model, [vertices[index], vertices[index + 1], vertices[index + 2]]);
        for (let axis = 0; axis < 3; axis += 1) {
          low[axis] = Math.min(low[axis], point[axis]);
          high[axis] = Math.max(high[axis], point[axis]);
        }
      }
    });
    if (!low.every(Number.isFinite)) return false;
    this.target = low.map((value, axis) => (value + high[axis]) * 0.5);
    this.distance = Math.max(minDistance, Math.hypot(...high.map((value, axis) => value - low[axis])) * 1.25);
    this.draw();
    return true;
  }

  focusEntity(entityId) {
    const renderables = this.renderables.filter(({ entry }) => entry.entity_id === entityId);
    if (!renderables.length) return false;
    this.hiddenEntityIds.delete(entityId);
    this.isolatedEntityId = null;
    this.selectEntity(entityId);
    return this.frameRenderables(renderables, 0.08);
  }

  isolateEntity(entityId) {
    if (!this.renderables.some(({ entry }) => entry.entity_id === entityId)) return false;
    this.hiddenEntityIds.delete(entityId);
    this.isolatedEntityId = entityId;
    this.draw();
    return true;
  }

  hideEntity(entityId) {
    if (!this.renderables.some(({ entry }) => entry.entity_id === entityId)) return false;
    if (this.isolatedEntityId === entityId) this.isolatedEntityId = null;
    this.hiddenEntityIds.add(entityId);
    this.draw();
    return true;
  }

  showEntity(entityId) {
    if (!this.renderables.some(({ entry }) => entry.entity_id === entityId)) return false;
    this.hiddenEntityIds.delete(entityId);
    this.draw();
    return true;
  }

  showAllEntities() {
    this.hiddenEntityIds.clear();
    this.isolatedEntityId = null;
    this.draw();
  }

  isVisible(entry) {
    const entityId = entry.entity_id;
    return !this.hiddenEntityIds.has(entityId) && (!this.isolatedEntityId || entityId === this.isolatedEntityId);
  }

  visibilityState(entityId) {
    return {
      available: this.renderables.some(({ entry }) => entry.entity_id === entityId),
      hidden: this.hiddenEntityIds.has(entityId),
      isolated: this.isolatedEntityId === entityId,
      filtered: this.hiddenEntityIds.size > 0 || Boolean(this.isolatedEntityId),
    };
  }

  resize() {
    if (!this.gl) return;
    const ratio = Math.min(devicePixelRatio || 1, 2),
      width = Math.max(1, Math.round(this.canvas.clientWidth * ratio)),
      height = Math.max(1, Math.round(this.canvas.clientHeight * ratio));
    if (this.canvas.width !== width || this.canvas.height !== height) {
      this.canvas.width = width;
      this.canvas.height = height;
      this.resizePickTarget(width, height);
    }
    this.draw();
  }

  draw() {
    const gl = this.gl;
    if (!gl || this.canvas.hidden || !this.canvas.width || !this.canvas.height) return;
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0.055, 0.07, 0.085, 1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(this.program);
    const viewProjection = this.viewProjection();
    gl.uniformMatrix4fv(this.locations.viewProjection, false, viewProjection);
    this.renderables.forEach(({ color, entry, localMatrix, mesh }) => {
      if (!this.isVisible(entry)) return;
      const pose = this.transforms.get(entry.geometry_id) || entry.initial_world_pose,
        model = multiply(poseMatrix(pose, entry.scale_xyz || [1, 1, 1]), localMatrix);
      gl.uniformMatrix4fv(this.locations.model, false, model);
      gl.uniform3fv(
        this.locations.color,
        entry.entity_id === this.selectedEntityId ? [1.0, 0.52, 0.12] : color,
      );
      gl.bindVertexArray(mesh.vao);
      gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_INT, 0);
    });
    gl.bindVertexArray(null);
  }

  viewProjection() {
    const eye = [
        this.target[0] + this.distance * Math.cos(this.pitch) * Math.cos(this.yaw),
        this.target[1] + this.distance * Math.cos(this.pitch) * Math.sin(this.yaw),
        this.target[2] + this.distance * Math.sin(this.pitch),
      ],
      view = lookAt(eye, this.target, [0, 0, 1]),
      projection = perspective(
        0.75,
        this.canvas.width / this.canvas.height,
        Math.max(0.01, this.distance / 1000),
        this.distance * 50,
      );
    return multiply(projection, view);
  }

  resizePickTarget(width, height) {
    const gl = this.gl;
    if (!gl || !this.pickFramebuffer || !this.pickTexture || !this.pickDepth) return;
    gl.bindTexture(gl.TEXTURE_2D, this.pickTexture);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA8, width, height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
    gl.bindRenderbuffer(gl.RENDERBUFFER, this.pickDepth);
    gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT24, width, height);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.pickFramebuffer);
    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.pickTexture, 0);
    gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.pickDepth);
    const status = gl.checkFramebufferStatus(gl.FRAMEBUFFER);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    if (status !== gl.FRAMEBUFFER_COMPLETE) throw new Error("3D picking framebuffer is incomplete.");
  }

  pickAt(clientX, clientY) {
    const gl = this.gl,
      rect = this.canvas.getBoundingClientRect();
    if (!gl || !this.pickFramebuffer || !this.pickProgram || !rect.width || !rect.height) return;
    const x = Math.max(0, Math.min(this.canvas.width - 1, Math.floor((clientX - rect.left) * this.canvas.width / rect.width))),
      y = Math.max(0, Math.min(this.canvas.height - 1, Math.floor((rect.bottom - clientY) * this.canvas.height / rect.height))),
      pixel = new Uint8Array(4);
    gl.bindFramebuffer(gl.FRAMEBUFFER, this.pickFramebuffer);
    gl.viewport(0, 0, this.canvas.width, this.canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.useProgram(this.pickProgram);
    gl.uniformMatrix4fv(this.pickLocations.viewProjection, false, this.viewProjection());
    this.renderables.forEach(({ entry, localMatrix, mesh, pickId }) => {
      if (!this.isVisible(entry)) return;
      const pose = this.transforms.get(entry.geometry_id) || entry.initial_world_pose,
        model = multiply(poseMatrix(pose, entry.scale_xyz || [1, 1, 1]), localMatrix);
      gl.uniformMatrix4fv(this.pickLocations.model, false, model);
      gl.uniform4f(
        this.pickLocations.color,
        (pickId & 255) / 255,
        ((pickId >> 8) & 255) / 255,
        ((pickId >> 16) & 255) / 255,
        1,
      );
      gl.bindVertexArray(mesh.vao);
      gl.drawElements(gl.TRIANGLES, mesh.count, gl.UNSIGNED_INT, 0);
    });
    gl.readPixels(x, y, 1, 1, gl.RGBA, gl.UNSIGNED_BYTE, pixel);
    gl.bindFramebuffer(gl.FRAMEBUFFER, null);
    const pickId = pixel[0] | (pixel[1] << 8) | (pixel[2] << 16),
      picked = pickId ? this.renderables[pickId - 1] : null;
    this.selectedGeometryId = picked?.entry.geometry_id || null;
    this.selectedEntityId = picked?.entry.entity_id || null;
    this.draw();
    this.onSelect(this.selectionState());
  }

  selectionState() {
    const rendered = this.renderables.find(({ entry }) => entry.geometry_id === this.selectedGeometryId);
    if (!rendered) return null;
    const { entry } = rendered,
      pose = this.transforms.get(entry.geometry_id) || entry.initial_world_pose || null;
    return {
      entity_id: entry.entity_id || null,
      geometry_id: entry.geometry_id,
      link_id: entry.link_id || null,
      purpose: entry.purpose || null,
      representation: entry.representation || null,
      motion_class: entry.motion_class || null,
      scale_xyz: entry.scale_xyz || [1, 1, 1],
      local_pose: entry.local_pose || null,
      initial_world_pose: entry.initial_world_pose || null,
      current_world_pose: pose,
      generation: this.currentFrame?.generation ?? this.index?.initial_transform?.generation ?? null,
      sim_tick: this.currentFrame?.sim_tick ?? this.index?.initial_transform?.sim_tick ?? null,
      sim_time_s: this.currentFrame?.sim_time_s ?? this.index?.initial_transform?.sim_time_s ?? null,
    };
  }

  selectEntity(entityId) {
    const rendered = this.renderables.find(({ entry }) => entry.entity_id === entityId);
    this.selectedEntityId = entityId || null;
    this.selectedGeometryId = rendered?.entry.geometry_id || null;
    this.draw();
    return this.selectionState();
  }

  clearSelection() {
    this.selectedGeometryId = null;
    this.selectedEntityId = null;
    this.draw();
  }

  installControls() {
    this.canvas.addEventListener("contextmenu", (event) => event.preventDefault());
    this.canvas.addEventListener("pointerdown", (event) => {
      this.canvas.setPointerCapture(event.pointerId);
      this.pointer = {
        button: event.button,
        moved: false,
        startX: event.clientX,
        startY: event.clientY,
        x: event.clientX,
        y: event.clientY,
      };
      this.canvas.focus();
    });
    this.canvas.addEventListener("pointermove", (event) => {
      if (!this.pointer) return;
      const dx = event.clientX - this.pointer.x,
        dy = event.clientY - this.pointer.y;
      if (Math.hypot(event.clientX - this.pointer.startX, event.clientY - this.pointer.startY) > 4)
        this.pointer.moved = true;
      this.pointer.x = event.clientX;
      this.pointer.y = event.clientY;
      if (this.pointer.button === 0) {
        this.yaw -= dx * 0.008;
        this.pitch = Math.max(-1.5, Math.min(1.5, this.pitch + dy * 0.008));
      } else {
        const scale = this.distance * 0.0018,
          right = [-Math.sin(this.yaw), Math.cos(this.yaw), 0],
          up = [-Math.cos(this.yaw) * Math.sin(this.pitch), -Math.sin(this.yaw) * Math.sin(this.pitch), Math.cos(this.pitch)];
        this.target = this.target.map((value, axis) => value - right[axis] * dx * scale + up[axis] * dy * scale);
      }
      this.draw();
    });
    this.canvas.addEventListener("pointerup", (event) => {
      const pointer = this.pointer;
      this.pointer = null;
      if (pointer?.button === 0 && !pointer.moved) this.pickAt(event.clientX, event.clientY);
    });
    const release = () => { this.pointer = null; };
    this.canvas.addEventListener("pointercancel", release);
    this.canvas.addEventListener("wheel", (event) => {
      event.preventDefault();
      this.distance = Math.max(0.05, this.distance * Math.exp(event.deltaY * 0.001));
      this.draw();
    }, { passive: false });
    this.canvas.addEventListener("keydown", (event) => {
      const key = event.key.toLowerCase();
      if (key === "f") {
        event.preventDefault();
        this.fit();
        return;
      }
      const forward = [Math.cos(this.yaw), Math.sin(this.yaw), 0],
        right = [-Math.sin(this.yaw), Math.cos(this.yaw), 0],
        amount = Math.max(0.02, this.distance * 0.04);
      let delta = null;
      if (key === "w") delta = forward.map((value) => value * amount);
      else if (key === "s") delta = forward.map((value) => -value * amount);
      else if (key === "a") delta = right.map((value) => -value * amount);
      else if (key === "d") delta = right.map((value) => value * amount);
      else if (key === "q") delta = [0, 0, -amount];
      else if (key === "e") delta = [0, 0, amount];
      if (!delta) return;
      event.preventDefault();
      this.target = this.target.map((value, axis) => value + delta[axis]);
      this.draw();
    });
  }
}

function shader(gl, kind, source) {
  const value = gl.createShader(kind);
  gl.shaderSource(value, source);
  gl.compileShader(value);
  if (!gl.getShaderParameter(value, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(value));
  return value;
}

async function mapLimited(values, concurrency, operation) {
  let cursor = 0;
  async function worker() {
    while (cursor < values.length) {
      const index = cursor;
      cursor += 1;
      await operation(values[index]);
    }
  }
  await Promise.all(Array.from({ length: Math.min(concurrency, values.length) }, worker));
}

function readVertices(buffer, dtype, count) {
  if (!count) throw new Error("Recorded mesh has no vertices.");
  if (dtype === "float32") return new Float32Array(buffer, 0, count * 3).slice();
  if (dtype === "float64") return Float32Array.from(new Float64Array(buffer, 0, count * 3));
  throw new Error(`Unsupported mesh vertex dtype: ${dtype}`);
}

function readIndices(buffer, offset, dtype, count) {
  if (!count) throw new Error("Recorded mesh has no triangle indices.");
  if (dtype === "uint16") return Uint32Array.from(new Uint16Array(buffer, offset, count));
  if (dtype === "uint32") return new Uint32Array(buffer, offset, count).slice();
  if (dtype === "uint64") {
    const view = new DataView(buffer), values = new Uint32Array(count);
    for (let index = 0; index < count; index += 1) {
      const value = view.getBigUint64(offset + index * 8, true);
      if (value > 0xffffffffn) throw new Error("Recorded mesh index exceeds the WebGL 2 uint32 limit.");
      values[index] = Number(value);
    }
    return values;
  }
  throw new Error(`Unsupported mesh index dtype: ${dtype}`);
}

function normalsFor(vertices, indices) {
  const normals = new Float32Array(vertices.length);
  for (let index = 0; index < indices.length; index += 3) {
    const ia = indices[index] * 3, ib = indices[index + 1] * 3, ic = indices[index + 2] * 3,
      ax = vertices[ib] - vertices[ia], ay = vertices[ib + 1] - vertices[ia + 1], az = vertices[ib + 2] - vertices[ia + 2],
      bx = vertices[ic] - vertices[ia], by = vertices[ic + 1] - vertices[ia + 1], bz = vertices[ic + 2] - vertices[ia + 2],
      nx = ay * bz - az * by, ny = az * bx - ax * bz, nz = ax * by - ay * bx;
    [ia, ib, ic].forEach((at) => { normals[at] += nx; normals[at + 1] += ny; normals[at + 2] += nz; });
  }
  for (let index = 0; index < normals.length; index += 3) {
    const length = Math.hypot(normals[index], normals[index + 1], normals[index + 2]) || 1;
    normals[index] /= length; normals[index + 1] /= length; normals[index + 2] /= length;
  }
  return normals;
}

function primitiveMesh(value) {
  if (value.representation === "box") return box(value.size_xyz_m);
  if (value.representation === "sphere") return sphere(value.radius_m, value.radius_m, 20, 12);
  if (value.representation === "cylinder") return cylinder(value.radius_m, value.axial_length_m, value.axis, 24);
  if (value.representation === "capsule") return capsule(value.radius_m, value.axial_length_m, value.axis, 24, 8);
  return null;
}

function box(size = [1, 1, 1]) {
  const [x, y, z] = size.map((item) => item * 0.5),
    vertices = new Float32Array([-x,-y,-z, x,-y,-z, x,y,-z, -x,y,-z, -x,-y,z, x,-y,z, x,y,z, -x,y,z]),
    indices = new Uint32Array([0,2,1,0,3,2,4,5,6,4,6,7,0,1,5,0,5,4,1,2,6,1,6,5,2,3,7,2,7,6,3,0,4,3,4,7]);
  return { vertices, indices };
}

function sphere(radius = 0.5, half = radius, columns = 20, rows = 12) {
  const vertices = [], indices = [];
  for (let row = 0; row <= rows; row += 1) {
    const phi = Math.PI * row / rows;
    for (let column = 0; column <= columns; column += 1) {
      const theta = Math.PI * 2 * column / columns;
      vertices.push(radius * Math.sin(phi) * Math.cos(theta), radius * Math.sin(phi) * Math.sin(theta), half * Math.cos(phi));
    }
  }
  for (let row = 0; row < rows; row += 1) for (let column = 0; column < columns; column += 1) {
    const a = row * (columns + 1) + column, b = a + columns + 1;
    indices.push(a, b, a + 1, b, b + 1, a + 1);
  }
  return { vertices: new Float32Array(vertices), indices: new Uint32Array(indices) };
}

function cylinder(radius, length, axis = "z", columns = 24) {
  const vertices = [], indices = [], half = length * 0.5;
  for (let side = 0; side < 2; side += 1) for (let index = 0; index < columns; index += 1) {
    const angle = Math.PI * 2 * index / columns;
    vertices.push(radius * Math.cos(angle), radius * Math.sin(angle), side ? half : -half);
  }
  vertices.push(0, 0, -half, 0, 0, half);
  for (let index = 0; index < columns; index += 1) {
    const next = (index + 1) % columns;
    indices.push(index, next, columns + index, next, columns + next, columns + index);
    indices.push(columns * 2, next, index, columns * 2 + 1, columns + index, columns + next);
  }
  rotateAxis(vertices, axis);
  return { vertices: new Float32Array(vertices), indices: new Uint32Array(indices) };
}

function capsule(radius, length, axis, columns, rows) {
  const result = sphere(radius, radius + length * 0.5, columns, rows * 2);
  if (axis !== "z") rotateAxis(result.vertices, axis);
  return result;
}

function rotateAxis(vertices, axis) {
  if (axis === "z") return;
  for (let index = 0; index < vertices.length; index += 3) {
    const x = vertices[index], y = vertices[index + 1], z = vertices[index + 2];
    if (axis === "x") { vertices[index] = z; vertices[index + 1] = y; vertices[index + 2] = x; }
    else { vertices[index] = x; vertices[index + 1] = z; vertices[index + 2] = y; }
  }
}

function colorFor(value) {
  let hash = 2166136261;
  for (const char of String(value)) hash = Math.imul(hash ^ char.charCodeAt(0), 16777619);
  const hue = ((hash >>> 0) % 360) / 360;
  return hsl(hue, 0.42, 0.52);
}

function hsl(h, s, l) {
  const f = (n) => { const k = (n + h * 12) % 12; return l - s * Math.min(l, 1 - l) * Math.max(-1, Math.min(k - 3, 9 - k, 1)); };
  return [f(0), f(8), f(4)];
}

function identity() { return new Float32Array([1,0,0,0, 0,1,0,0, 0,0,1,0, 0,0,0,1]); }

function poseMatrix(pose, scale = [1, 1, 1]) {
  if (!pose) return identity();
  const [x, y, z, w] = pose.quat_xyzw || [0, 0, 0, 1], [sx, sy, sz] = scale, [tx, ty, tz] = pose.xyz_m || [0, 0, 0],
    xx=x*x, yy=y*y, zz=z*z, xy=x*y, xz=x*z, yz=y*z, wx=w*x, wy=w*y, wz=w*z;
  return new Float32Array([
    (1-2*(yy+zz))*sx, (2*(xy+wz))*sx, (2*(xz-wy))*sx, 0,
    (2*(xy-wz))*sy, (1-2*(xx+zz))*sy, (2*(yz+wx))*sy, 0,
    (2*(xz+wy))*sz, (2*(yz-wx))*sz, (1-2*(xx+yy))*sz, 0,
    tx, ty, tz, 1,
  ]);
}

function multiply(a, b) {
  const out = new Float32Array(16);
  for (let column = 0; column < 4; column += 1) for (let row = 0; row < 4; row += 1)
    out[column * 4 + row] = a[row] * b[column * 4] + a[4 + row] * b[column * 4 + 1] + a[8 + row] * b[column * 4 + 2] + a[12 + row] * b[column * 4 + 3];
  return out;
}

function transformPoint(matrix, point) {
  const [x, y, z] = point;
  return [matrix[0]*x+matrix[4]*y+matrix[8]*z+matrix[12], matrix[1]*x+matrix[5]*y+matrix[9]*z+matrix[13], matrix[2]*x+matrix[6]*y+matrix[10]*z+matrix[14]];
}

function perspective(fov, aspect, near, far) {
  const f = 1 / Math.tan(fov / 2), nf = 1 / (near - far);
  return new Float32Array([f/aspect,0,0,0, 0,f,0,0, 0,0,(far+near)*nf,-1, 0,0,2*far*near*nf,0]);
}

function lookAt(eye, target, up) {
  const z = normalize(eye.map((value, axis) => value - target[axis])), x = normalize(cross(up, z)), y = cross(z, x);
  return new Float32Array([x[0],y[0],z[0],0, x[1],y[1],z[1],0, x[2],y[2],z[2],0, -dot(x,eye),-dot(y,eye),-dot(z,eye),1]);
}
function normalize(value) { const length = Math.hypot(...value) || 1; return value.map((item) => item / length); }
function cross(a,b) { return [a[1]*b[2]-a[2]*b[1], a[2]*b[0]-a[0]*b[2], a[0]*b[1]-a[1]*b[0]]; }
function dot(a,b) { return a.reduce((total, value, index) => total + value * b[index], 0); }
