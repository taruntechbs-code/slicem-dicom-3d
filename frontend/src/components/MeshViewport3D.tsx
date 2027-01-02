import React, { useEffect, useRef, useState, useCallback } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RotateCcw, Loader2 } from 'lucide-react';
import { StructureReport } from '../types/case';
import { api } from '../lib/api';
import { getStructureColor } from '../lib/colors';

const GRID_SIZE = 200;
const WIRE_HIGHLIGHT = new THREE.Color(0xffffff);

interface StructureDisplay {
  group: THREE.Group;
  solid: THREE.Object3D;
  wire?: { group: THREE.Group; material: THREE.LineBasicMaterial };
}

function disposeModel(root: THREE.Object3D) {
  const materials = new Set<THREE.Material>();
  const geometries = new Set<THREE.BufferGeometry>();
  const textures = new Set<THREE.Texture>();
  root.traverse((node) => {
    if (!(node instanceof THREE.Mesh || node instanceof THREE.LineSegments)) return;
    geometries.add(node.geometry);
    for (const material of Array.isArray(node.material) ? node.material : [node.material]) {
      materials.add(material);
      for (const value of Object.values(material)) {
        if (value instanceof THREE.Texture) textures.add(value);
      }
    }
  });
  textures.forEach((texture) => texture.dispose());
  materials.forEach((material) => material.dispose());
  geometries.forEach((geometry) => geometry.dispose());
}

function makeWireframe(display: StructureDisplay): NonNullable<StructureDisplay['wire']> {
  const group = new THREE.Group();
  const material = new THREE.LineBasicMaterial({ transparent: true, depthWrite: false, toneMapped: false });
  display.group.updateWorldMatrix(true, true);
  display.solid.traverse((node) => {
    if (!(node instanceof THREE.Mesh)) return;
    const edges = new THREE.LineSegments(new THREE.WireframeGeometry(node.geometry), material);
    edges.matrixAutoUpdate = false;
    // The case and structure groups have identity transforms. Carry the GLB
    // node's transform over to the sibling wireframe group.
    edges.matrix.copy(node.matrixWorld);
    group.add(edges);
  });
  display.group.add(group);
  return { group, material };
}

/** Smooth lighting normals only. Vertex positions and exported geometry stay intact. */
function applyNormalShading(geometry: THREE.BufferGeometry, smooth: boolean) {
  if (!geometry.getAttribute('normal')) geometry.computeVertexNormals();
  const normals = geometry.getAttribute('normal');
  if (!normals || !geometry.index) return;

  const base: Float32Array = geometry.userData.baseNormals ?? new Float32Array(normals.array);
  geometry.userData.baseNormals = base;
  if (smooth && !geometry.userData.shadingNormals) {
    const weights = new Float32Array(base.length);
    const index = geometry.index.array;
    const threshold = Math.cos(Math.PI / 4);
    const accumulate = (a: number, b: number) => {
      const similarity = base[a] * base[b] + base[a + 1] * base[b + 1] + base[a + 2] * base[b + 2];
      if (similarity < threshold) return;
      for (let axis = 0; axis < 3; axis++) {
        weights[a + axis] += base[b + axis];
        weights[b + axis] += base[a + axis];
      }
    };
    for (let i = 0; i < index.length; i += 3) {
      const a = 3 * index[i];
      const b = 3 * index[i + 1];
      const c = 3 * index[i + 2];
      accumulate(a, b);
      accumulate(b, c);
      accumulate(c, a);
    }
    const filtered = base.slice();
    for (let i = 0; i < base.length; i += 3) {
      const length = Math.hypot(weights[i], weights[i + 1], weights[i + 2]);
      if (length === 0) continue;
      const x = 0.55 * base[i] + 0.45 * weights[i] / length;
      const y = 0.55 * base[i + 1] + 0.45 * weights[i + 1] / length;
      const z = 0.55 * base[i + 2] + 0.45 * weights[i + 2] / length;
      const norm = Math.hypot(x, y, z);
      filtered[i] = x / norm;
      filtered[i + 1] = y / norm;
      filtered[i + 2] = z / norm;
    }
    geometry.userData.shadingNormals = filtered;
  }
  (normals.array as Float32Array).set(smooth ? geometry.userData.shadingNormals : base);
  normals.needsUpdate = true;
}

interface MeshViewport3DProps {
  caseId: string;
  structures: StructureReport[];
  selectedStructureId: number | null;
  onSelectStructure: (id: number | null) => void;
  visibleStructures: Record<number, boolean>;
  structureOpacities: Record<number, number>;
  wireframe: boolean;
  onToggleWireframe: () => void;
}

export const MeshViewport3D: React.FC<MeshViewport3DProps> = ({
  caseId,
  structures,
  selectedStructureId,
  onSelectStructure,
  visibleStructures,
  structureOpacities,
  wireframe,
  onToggleWireframe,
}) => {
  const mountRef = useRef<HTMLDivElement>(null);
  const [isLoading, setIsLoading] = useState<boolean>(true);
  const [isSmoothed, setIsSmoothed] = useState<boolean>(true);

  const selectedCallback = useRef(onSelectStructure);
  selectedCallback.current = onSelectStructure;
  const presentation = useRef({ isSmoothed, visibleStructures, selectedStructureId, structureOpacities, wireframe });
  presentation.current = { isSmoothed, visibleStructures, selectedStructureId, structureOpacities, wireframe };

  // References for Three.js state
  const sceneRef = useRef<THREE.Scene | null>(null);
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const meshesGroupRef = useRef<THREE.Group | null>(null);
  const gridRef = useRef<THREE.GridHelper | null>(null);
  const meshMapRef = useRef<Map<number, StructureDisplay>>(new Map());

  const showStructure = useCallback((display: StructureDisplay, structure: StructureReport) => {
    const state = presentation.current;
    display.group.visible = state.visibleStructures[structure.id] ?? true;
    const opacity = state.structureOpacities[structure.id] ?? 0.9;
    const selected = state.selectedStructureId === structure.id;
    const color = getStructureColor(structure);
    display.solid.visible = !state.wireframe;
    if (state.wireframe && display.group.visible && !display.wire) {
      display.wire = makeWireframe(display);
    }
    if (display.wire) {
      display.wire.group.visible = state.wireframe;
      display.wire.material.color.set(color).lerp(WIRE_HIGHLIGHT, selected ? 0.58 : 0.44);
      display.wire.material.opacity = opacity;
    }

    display.solid.traverse((node) => {
      if (!(node instanceof THREE.Mesh)) return;
      const materials = Array.isArray(node.material) ? node.material : [node.material];
      for (const mat of materials) {
        if (!(mat instanceof THREE.MeshStandardMaterial)) continue;
        mat.color.set(color);
        if (mat.vertexColors || mat.transparent !== (opacity < 0.99)) mat.needsUpdate = true;
        mat.vertexColors = false;
        mat.roughness = 0.52;
        mat.metalness = 0.05;
        mat.opacity = opacity;
        mat.transparent = opacity < 0.99;
        mat.emissive.set(selected ? color : 0x000000);
        mat.emissiveIntensity = selected ? 0.25 : 0;
      }
    });
  }, []);

  // Fit the visible geometry using the limiting field of view so the mesh
  // stays in frame as it rotates, including in a narrow viewport.
  const frameScene = useCallback(() => {
    const camera = cameraRef.current;
    const controls = controlsRef.current;
    if (!camera || !controls) return;

    const box = new THREE.Box3();
    const bounds = new THREE.Box3();
    for (const display of meshMapRef.current.values()) {
      if (display.group.visible) box.union(bounds.setFromObject(display.solid));
    }
    if (box.isEmpty()) return;

    const sphere = box.getBoundingSphere(new THREE.Sphere());
    const radius = Math.max(sphere.radius, 0.0001);
    const vertical = THREE.MathUtils.degToRad(camera.getEffectiveFOV()) / 2;
    const horizontal = Math.atan(Math.tan(vertical) * camera.aspect);
    const distance = 1.15 * radius / Math.sin(Math.min(vertical, horizontal));
    const direction = new THREE.Vector3(0.7, 0.5, 0.9).normalize();
    camera.position.copy(sphere.center).addScaledVector(direction, distance);
    camera.near = radius / 100;
    camera.far = distance * 40;
    camera.updateProjectionMatrix();
    controls.minDistance = radius / 20;
    controls.maxDistance = distance * 20;
    controls.target.copy(sphere.center);
    controls.update();

    const grid = gridRef.current;
    if (grid) {
      grid.position.set(sphere.center.x, box.min.y - radius * 0.08, sphere.center.z);
      grid.scale.setScalar(3 * radius / GRID_SIZE);
    }
  }, []);

  // Initialize Three.js scene, camera, lights, and animation loop
  useEffect(() => {
    const container = mountRef.current;
    if (!container) return;

    const width = container.clientWidth || 500;
    const height = container.clientHeight || 450;

    // Scene
    const scene = new THREE.Scene();
    scene.background = new THREE.Color(0x000000); // Apple Canvas Black
    sceneRef.current = scene;

    // Camera
    const camera = new THREE.PerspectiveCamera(45, width / height, 0.1, 2000);
    camera.position.set(0, 50, 150);
    cameraRef.current = camera;

    // Renderer
    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' });
    const updatePixelRatio = () => {
      const multisampled = renderer.getContext().getContextAttributes()?.antialias;
      const minimum = multisampled ? 1 : 1.5;
      renderer.setPixelRatio(Math.min(Math.max(window.devicePixelRatio, minimum), 2));
    };
    updatePixelRatio();
    renderer.setSize(width, height);
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.1;
    container.appendChild(renderer.domElement);

    // Controls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.rotateSpeed = 0.8;
    controlsRef.current = controls;

    // Studio Lighting
    const ambientLight = new THREE.HemisphereLight(0xf5f5f7, 0x454549, 1.15);
    scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.8);
    dirLight1.position.set(120, 200, 150);
    scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0xc4c4c9, 0.35);
    dirLight2.position.set(-120, -100, -150);
    scene.add(dirLight2);

    const topLight = new THREE.DirectionalLight(0x8bbcff, 0.14);
    topLight.position.set(0, 250, 0);
    scene.add(topLight);

    // Subtle orientation grid
    const grid = new THREE.GridHelper(GRID_SIZE, 20, 0x1c1c1e, 0x141416);
    grid.position.y = -40;
    scene.add(grid);
    gridRef.current = grid;

    // Group holding all loaded structure meshes
    const meshesGroup = new THREE.Group();
    scene.add(meshesGroup);
    meshesGroupRef.current = meshesGroup;

    // Animation Loop
    let animationFrameId: number;
    const animate = () => {
      animationFrameId = requestAnimationFrame(animate);
      controls.update();
      renderer.render(scene, camera);
    };
    animate();

    // Resize Handler
    const handleResize = () => {
      if (!container || !renderer || !camera) return;
      const w = container.clientWidth;
      const h = container.clientHeight;
      if (w === 0 || h === 0) return;
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      updatePixelRatio();
      renderer.setSize(w, h);
    };

    const resizeObserver = new ResizeObserver(handleResize);
    resizeObserver.observe(container);

    // Click Raycasting for structure selection
    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2();

    const handleClick = (event: MouseEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

      raycaster.setFromCamera(mouse, camera);
      // Keep triangle picking in wireframe mode, without competing line hits.
      const solids = Array.from(meshMapRef.current.values())
        .filter((display) => display.group.visible)
        .map((display) => display.solid);
      const intersects = raycaster.intersectObjects(solids, true);

      if (intersects.length > 0) {
        let obj: THREE.Object3D | null = intersects[0].object;
        while (obj && obj !== meshesGroup) {
          if (obj.userData && typeof obj.userData.structureId === 'number') {
            selectedCallback.current(obj.userData.structureId);
            return;
          }
          obj = obj.parent;
        }
      }
    };

    renderer.domElement.addEventListener('click', handleClick);

    return () => {
      resizeObserver.disconnect();
      renderer.domElement.removeEventListener('click', handleClick);
      cancelAnimationFrame(animationFrameId);
      controls.dispose();
      gridRef.current?.dispose();
      renderer.dispose();
      renderer.forceContextLoss();
      sceneRef.current = null;
      cameraRef.current = null;
      controlsRef.current = null;
      meshesGroupRef.current = null;
      gridRef.current = null;
      if (renderer.domElement && container.contains(renderer.domElement)) {
        container.removeChild(renderer.domElement);
      }
    };
  }, []);

  // Load structure GLTF meshes
  useEffect(() => {
    if (!sceneRef.current || !meshesGroupRef.current) return;

    const meshesGroup = meshesGroupRef.current;
    const structuresWithMesh = structures.filter((s) => s.mesh_files?.glb);
    if (structuresWithMesh.length === 0) {
      setIsLoading(false);
      return;
    }
    setIsLoading(true);
    let active = true;
    let remaining = structuresWithMesh.length;
    const loader = new GLTFLoader();
    const settled = () => {
      if (active && --remaining === 0) {
        setIsLoading(false);
        frameScene();
      }
    };

    structuresWithMesh.forEach((st) => {
      loader.load(api.getMeshAssetUrl(caseId, st.mesh_files.glb), (gltf) => {
        const root = gltf.scene;
        if (!active) {
          disposeModel(root);
          return;
        }
        root.userData = {structureId: st.id, name: st.name};
        root.traverse((node) => {
          if (node instanceof THREE.Mesh) {
            node.userData.structureId = st.id;
            applyNormalShading(node.geometry, presentation.current.isSmoothed);
          }
        });
        const display = { group: new THREE.Group(), solid: root };
        display.group.add(root);
        meshesGroup.add(display.group);
        meshMapRef.current.set(st.id, display);
        showStructure(display, st);
        settled();
      }, undefined, settled);
    });
    return () => {
      active = false;
      for (const root of [...meshesGroup.children]) {
        disposeModel(root);
        meshesGroup.remove(root);
      }
      meshMapRef.current.clear();
    };
  }, [caseId, structures, frameScene, showStructure]);

  // Apply the display-normal preference to currently loaded meshes.
  useEffect(() => {
    if (!meshesGroupRef.current) return;
    meshesGroupRef.current.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;
        if (mesh.geometry) {
          applyNormalShading(mesh.geometry, isSmoothed);
        }
      }
    });
  }, [isSmoothed]);

  // Update loaded meshes in place without refetching the case assets.
  useEffect(() => {
    for (const structure of structures) {
      const display = meshMapRef.current.get(structure.id);
      if (display) showStructure(display, structure);
    }
  }, [structures, visibleStructures, structureOpacities, wireframe, selectedStructureId, showStructure]);

  return (
    <div className="relative w-full h-full min-h-[420px] rounded-2xl overflow-hidden bg-black border border-white/[0.08] flex items-center justify-center">
      {/* Three.js canvas container */}
      <div ref={mountRef} className="w-full h-full cursor-grab active:cursor-grabbing" />

      {/* Top Floating Frosted Controls */}
      <div className="absolute top-3 right-3 flex items-center gap-2 z-10">
        <button
          onClick={() => setIsSmoothed(!isSmoothed)}
          className={`px-3 py-1.5 rounded-full text-xs font-medium backdrop-blur-xl transition-all duration-200 border ${
            isSmoothed
              ? 'bg-[#1C1C1E]/80 hover:bg-[#2C2C2E] text-[#30D158] border-white/[0.08]'
              : 'bg-[#1C1C1E]/80 hover:bg-[#2C2C2E] text-[#FF9F0A] border-white/[0.08]'
          }`}
          aria-pressed={isSmoothed}
          title="Toggle normal smoothing without changing mesh geometry"
        >
          {isSmoothed ? 'Smooth Lighting' : 'Base Lighting'}
        </button>

        <button
          onClick={onToggleWireframe}
          className={`px-3 py-1.5 rounded-full text-xs font-medium backdrop-blur-xl transition-all duration-200 border ${
            wireframe
              ? 'bg-[#0A84FF] text-white border-transparent shadow-sm'
              : 'bg-[#1C1C1E]/80 hover:bg-[#2C2C2E] text-[#F5F5F7] border-white/[0.08]'
          }`}
          aria-pressed={wireframe}
          title="Toggle Wireframe"
        >
          Wireframe
        </button>

        <button
          onClick={frameScene}
          className="p-1.5 rounded-full bg-[#1C1C1E]/80 hover:bg-[#2C2C2E] border border-white/[0.08] text-[#F5F5F7] backdrop-blur-xl transition-all duration-200 flex items-center justify-center"
          title="Reset Camera Framing"
        >
          <RotateCcw className="w-3.5 h-3.5" />
        </button>
      </div>

      {/* Loading Overlay */}
      {isLoading && (
        <div className="absolute inset-0 bg-black/60 backdrop-blur-sm flex flex-col items-center justify-center gap-2 z-20 pointer-events-none">
          <Loader2 className="w-6 h-6 text-[#0A84FF] animate-spin" />
          <span className="text-xs font-medium text-[#86868B]">Loading 3D Models...</span>
        </div>
      )}

      {/* Minimal HUD Help */}
      <div className="absolute bottom-2.5 left-3 text-[10px] text-[#86868B] pointer-events-none bg-[#141416]/80 backdrop-blur-md px-3 py-1 rounded-full border border-white/[0.08]">
        Rotate · Pan · Zoom · Click to Inspect
      </div>
    </div>
  );
};
