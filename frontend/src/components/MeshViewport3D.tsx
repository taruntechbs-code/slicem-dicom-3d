import React, { useEffect, useRef, useState, useCallback } from 'react';
import * as THREE from 'three';
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js';
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js';
import { RotateCcw, Loader2 } from 'lucide-react';
import { StructureReport } from '../types/case';
import { api } from '../lib/api';
import { getStructureColor } from '../lib/colors';

function disposeMeshes(root: THREE.Object3D) {
  const materials = new Set<THREE.Material>();
  const geometries = new Set<THREE.BufferGeometry>();
  const textures = new Set<THREE.Texture>();
  root.traverse((node) => {
    if (!(node instanceof THREE.Mesh)) return;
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

/**
 * Viewer-only Taubin smoothing (iterations=2, lambda=0.5, mu=-0.53).
 * Softens stair-stepping on the displayed surface.
 */
function applyTaubinSmoothingToGeometry(
  geometry: THREE.BufferGeometry,
  isSmoothed: boolean,
  iterations = 2,
  lambda = 0.5,
  mu = -0.53
) {
  const posAttr = geometry.attributes.position;
  if (!posAttr) return;

  if (!geometry.userData.rawPositions) {
    geometry.userData.rawPositions = new Float32Array(posAttr.array);
  }

  if (isSmoothed) {
    if (!geometry.userData.smoothedPositions) {
      const vertexCount = posAttr.count;
      const index = geometry.index;
      if (!index) {
        geometry.userData.smoothedPositions = geometry.userData.rawPositions.slice();
      } else {
        const indices = index.array;
        const neighbors: Set<number>[] = Array.from({ length: vertexCount }, () => new Set());
        for (let i = 0; i < indices.length; i += 3) {
          const a = indices[i];
          const b = indices[i + 1];
          const c = indices[i + 2];
          neighbors[a].add(b).add(c);
          neighbors[b].add(a).add(c);
          neighbors[c].add(a).add(b);
        }

        const currentPos = new Float32Array(geometry.userData.rawPositions);
        const tempPos = new Float32Array(vertexCount * 3);

        const performStep = (source: Float32Array, target: Float32Array, factor: number) => {
          for (let i = 0; i < vertexCount; i++) {
            const i3 = i * 3;
            const nbrs = neighbors[i];
            if (nbrs.size === 0) {
              target[i3] = source[i3];
              target[i3 + 1] = source[i3 + 1];
              target[i3 + 2] = source[i3 + 2];
              continue;
            }
            let avgX = 0, avgY = 0, avgZ = 0;
            nbrs.forEach((n) => {
              const n3 = n * 3;
              avgX += source[n3];
              avgY += source[n3 + 1];
              avgZ += source[n3 + 2];
            });
            const deg = nbrs.size;
            avgX /= deg;
            avgY /= deg;
            avgZ /= deg;

            target[i3] = source[i3] + factor * (avgX - source[i3]);
            target[i3 + 1] = source[i3 + 1] + factor * (avgY - source[i3 + 1]);
            target[i3 + 2] = source[i3 + 2] + factor * (avgZ - source[i3 + 2]);
          }
        };

        for (let it = 0; it < iterations; it++) {
          performStep(currentPos, tempPos, lambda);
          performStep(tempPos, currentPos, mu);
        }
        geometry.userData.smoothedPositions = currentPos;
      }
    }
    (posAttr.array as Float32Array).set(geometry.userData.smoothedPositions);
  } else {
    (posAttr.array as Float32Array).set(geometry.userData.rawPositions);
  }

  posAttr.needsUpdate = true;
  geometry.computeVertexNormals();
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
  const rendererRef = useRef<THREE.WebGLRenderer | null>(null);
  const controlsRef = useRef<OrbitControls | null>(null);
  const meshesGroupRef = useRef<THREE.Group | null>(null);
  const gridRef = useRef<THREE.GridHelper | null>(null);
  const meshMapRef = useRef<Map<number, THREE.Object3D>>(new Map());
  const initialCamPosRef = useRef<{ pos: THREE.Vector3; target: THREE.Vector3 } | null>(null);

  const showStructure = useCallback((object: THREE.Object3D, structure: StructureReport) => {
    const state = presentation.current;
    object.visible = state.visibleStructures[structure.id] ?? true;
    const opacity = state.structureOpacities[structure.id] ?? 0.9;
    const selected = state.selectedStructureId === structure.id;
    const color = getStructureColor(structure);
    object.traverse((node) => {
      if (!(node instanceof THREE.Mesh)) return;
      const materials = Array.isArray(node.material) ? node.material : [node.material];
      for (const mat of materials as THREE.MeshStandardMaterial[]) {
        mat.color.set(color);
        if (mat.vertexColors || mat.transparent !== (opacity < 0.99)) mat.needsUpdate = true;
        mat.vertexColors = false;
        mat.roughness = 0.35;
        mat.metalness = 0.15;
        mat.wireframe = state.wireframe;
        mat.opacity = opacity;
        mat.transparent = opacity < 0.99;
        mat.emissive.set(selected ? color : 0x000000);
        mat.emissiveIntensity = selected ? 0.25 : 0;
      }
    });
  }, []);

  // Frame and center camera on the bounding box of loaded meshes
  const frameScene = useCallback(() => {
    if (!meshesGroupRef.current || !cameraRef.current || !controlsRef.current) return;

    const box = new THREE.Box3().setFromObject(meshesGroupRef.current);
    if (box.isEmpty()) return;

    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const maxDim = Math.max(size.x, size.y, size.z, 20.0);

    // Auto-center orientation grid safely under the lowest anatomical vertex
    if (gridRef.current) {
      gridRef.current.position.set(center.x, box.min.y - 4.0, center.z);
    }

    const fov = cameraRef.current.fov * (Math.PI / 180);
    const cameraDistance = ((maxDim / 2) / Math.tan(fov / 2)) * 1.8;

    const newPos = new THREE.Vector3(
      center.x + cameraDistance * 0.7,
      center.y + cameraDistance * 0.5,
      center.z + cameraDistance * 0.9,
    );

    cameraRef.current.position.copy(newPos);
    cameraRef.current.lookAt(center);
    controlsRef.current.target.copy(center);
    controlsRef.current.update();

    initialCamPosRef.current = {
      pos: newPos.clone(),
      target: center.clone(),
    };
  }, []);

  const resetCamera = () => {
    if (initialCamPosRef.current && cameraRef.current && controlsRef.current) {
      cameraRef.current.position.copy(initialCamPosRef.current.pos);
      controlsRef.current.target.copy(initialCamPosRef.current.target);
      controlsRef.current.update();
    } else {
      frameScene();
    }
  };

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
    renderer.setSize(width, height);
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    renderer.toneMapping = THREE.ACESFilmicToneMapping;
    renderer.toneMappingExposure = 1.1;
    container.appendChild(renderer.domElement);
    rendererRef.current = renderer;

    // Controls
    const controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.dampingFactor = 0.05;
    controls.rotateSpeed = 0.8;
    controlsRef.current = controls;

    // Studio Lighting
    const ambientLight = new THREE.AmbientLight(0xffffff, 0.8);
    scene.add(ambientLight);

    const dirLight1 = new THREE.DirectionalLight(0xffffff, 0.9);
    dirLight1.position.set(120, 200, 150);
    scene.add(dirLight1);

    const dirLight2 = new THREE.DirectionalLight(0x86868b, 0.4);
    dirLight2.position.set(-120, -100, -150);
    scene.add(dirLight2);

    const topLight = new THREE.DirectionalLight(0x0a84ff, 0.25);
    topLight.position.set(0, 250, 0);
    scene.add(topLight);

    // Subtle orientation grid
    const grid = new THREE.GridHelper(200, 20, 0x1c1c1e, 0x141416);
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
      camera.aspect = w / h;
      camera.updateProjectionMatrix();
      renderer.setSize(w, h);
    };

    window.addEventListener('resize', handleResize);

    // Click Raycasting for structure selection
    const raycaster = new THREE.Raycaster();
    const mouse = new THREE.Vector2();

    const handleClick = (event: MouseEvent) => {
      const rect = renderer.domElement.getBoundingClientRect();
      mouse.x = ((event.clientX - rect.left) / rect.width) * 2 - 1;
      mouse.y = -((event.clientY - rect.top) / rect.height) * 2 + 1;

      raycaster.setFromCamera(mouse, camera);
      const intersects = raycaster.intersectObjects(meshesGroup.children, true);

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
      window.removeEventListener('resize', handleResize);
      renderer.domElement.removeEventListener('click', handleClick);
      cancelAnimationFrame(animationFrameId);
      controls.dispose();
      gridRef.current?.dispose();
      renderer.dispose();
      sceneRef.current = null;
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
          disposeMeshes(root);
          return;
        }
        root.userData = {structureId: st.id, name: st.name};
        root.traverse((node) => {
          if (node instanceof THREE.Mesh) {
            node.userData.structureId = st.id;
            applyTaubinSmoothingToGeometry(node.geometry, presentation.current.isSmoothed);
          }
        });
        showStructure(root, st);
        meshesGroup.add(root);
        meshMapRef.current.set(st.id, root);
        settled();
      }, undefined, settled);
    });
    return () => {
      active = false;
      for (const root of [...meshesGroup.children]) {
        disposeMeshes(root);
        meshesGroup.remove(root);
      }
      meshMapRef.current.clear();
    };
  }, [caseId, structures, frameScene, showStructure]);

  // Apply Taubin smoothing / raw vertex restore when toggle changes
  useEffect(() => {
    if (!meshesGroupRef.current) return;
    meshesGroupRef.current.traverse((child) => {
      if ((child as THREE.Mesh).isMesh) {
        const mesh = child as THREE.Mesh;
        if (mesh.geometry) {
          applyTaubinSmoothingToGeometry(mesh.geometry, isSmoothed);
        }
      }
    });
  }, [isSmoothed]);

  // Update loaded meshes in place without refetching the case assets.
  useEffect(() => {
    for (const structure of structures) {
      const root = meshMapRef.current.get(structure.id);
      if (root) showStructure(root, structure);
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
          title="Toggle viewer-only Taubin smoothing"
        >
          {isSmoothed ? 'Smooth (Taubin)' : 'Base Mesh'}
        </button>

        <button
          onClick={onToggleWireframe}
          className={`px-3 py-1.5 rounded-full text-xs font-medium backdrop-blur-xl transition-all duration-200 border ${
            wireframe
              ? 'bg-[#0A84FF] text-white border-transparent shadow-sm'
              : 'bg-[#1C1C1E]/80 hover:bg-[#2C2C2E] text-[#F5F5F7] border-white/[0.08]'
          }`}
          title="Toggle Wireframe"
        >
          Wireframe
        </button>

        <button
          onClick={resetCamera}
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
