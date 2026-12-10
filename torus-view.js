import {
  CanvasTexture, DirectionalLight, HemisphereLight, Mesh, MeshStandardMaterial,
  OrbitControls, PerspectiveCamera, RepeatWrapping, Scene, SRGBColorSpace,
  TorusGeometry, WebGLRenderer,
} from "./vendor/three-r186.min.js";

export function createTorusViews(canvases, dyeCanvases, {tools, reset, pad, onUnavailable}) {
  const surface = document.createElement("canvas");
  const context = surface.getContext("webgl2", {alpha: true, antialias: true});
  if (!context) return null;

  const renderer = new WebGLRenderer({canvas: surface, context, alpha: true, antialias: true});
  const camera = new PerspectiveCamera(35, 1, 0.1, 20);
  camera.position.set(0, -3.35, 4.12);
  const scene = new Scene();
  const geometry = new TorusGeometry(1, 0.43, 64, 128);
  const textures = dyeCanvases.map(canvas => {
    const texture = new CanvasTexture(canvas);
    texture.colorSpace = SRGBColorSpace;
    texture.wrapS = texture.wrapT = RepeatWrapping;
    // Match the angular origin of the dye coordinates in the fallback view.
    texture.offset.set(0.5 + 1.05 / (2 * Math.PI), 0.5 - 0.65 / (2 * Math.PI));
    return texture;
  });
  const material = new MeshStandardMaterial({map: textures[0], roughness: 0.44});
  scene.add(new Mesh(geometry, material));
  scene.add(new HemisphereLight(0xfff7ed, 0xabbee0, 1.05));
  const key = new DirectionalLight(0xfff2de, 2.2);
  key.position.set(-3, 3, 5);
  const fill = new DirectionalLight(0xbfd6ff, 0.85);
  fill.position.set(3, -4, 1);
  scene.add(key, fill);

  const lifetime = new AbortController();
  const {signal} = lifetime;
  let frame = null;

  function render() {
    frame = null;
    const pixelRatio = Math.min(window.devicePixelRatio || 1, 2);
    for (const [index, canvas] of canvases.entries()) {
      const width = Math.round(canvas.clientWidth * pixelRatio);
      const height = Math.round(canvas.clientHeight * pixelRatio);
      if (!width || !height) continue;
      if (surface.width !== width || surface.height !== height) renderer.setSize(width, height, false);
      if (camera.aspect !== width / height) {
        camera.aspect = width / height;
        camera.updateProjectionMatrix();
      }
      if (canvas.width !== width) canvas.width = width;
      if (canvas.height !== height) canvas.height = height;
      material.map = textures[index];
      renderer.render(scene, camera);
      const display = canvas.getContext("2d");
      display.clearRect(0, 0, width, height);
      display.drawImage(surface, 0, 0);
    }
  }

  function requestRender() {
    if (frame === null) frame = requestAnimationFrame(render);
  }

  const arrowTurns = {
    ArrowLeft: ["rotateLeft", 0.12], ArrowRight: ["rotateLeft", -0.12],
    ArrowUp: ["rotateUp", 0.12], ArrowDown: ["rotateUp", -0.12],
  };
  const fallbackSizes = canvases.map(canvas => [canvas.width, canvas.height]);
  // Both controls orbit the same camera so the two dye fields stay aligned.
  const controls = canvases.map(canvas => {
    const orbit = new OrbitControls(camera, canvas);
    orbit.enablePan = false;
    orbit.enableZoom = false;
    orbit.rotateSpeed = 0.65;
    orbit.addEventListener("change", requestRender);
    canvas.dataset.rotatable = "";
    canvas.tabIndex = 0;
    canvas.setAttribute("aria-describedby", "torus-rotation-hint");
    canvas.setAttribute("aria-keyshortcuts", "ArrowLeft ArrowRight ArrowUp ArrowDown");
    canvas.addEventListener("keydown", event => {
      const turn = arrowTurns[event.key];
      if (!turn || event.altKey || event.ctrlKey || event.metaKey) return;
      event.preventDefault();
      orbit[turn[0]](turn[1]);
    }, {signal});
    canvas.addEventListener("mousedown", event => {
      // Pointer rotation should not reset the active mixing controls.
      if (document.activeElement === pad) event.preventDefault();
    }, {signal});
    return orbit;
  });

  const observer = new ResizeObserver(requestRender);
  for (const canvas of canvases) observer.observe(canvas);
  reset.addEventListener("click", () => controls[0].reset(), {signal});
  tools.hidden = false;
  surface.addEventListener("webglcontextlost", () => {
    lifetime.abort();
    observer.disconnect();
    cancelAnimationFrame(frame);
    for (const [index, canvas] of canvases.entries()) {
      controls[index].dispose();
      delete canvas.dataset.rotatable;
      canvas.removeAttribute("tabindex");
      canvas.removeAttribute("aria-describedby");
      canvas.removeAttribute("aria-keyshortcuts");
      [canvas.width, canvas.height] = fallbackSizes[index];
    }
    renderer.dispose();
    tools.hidden = true;
    onUnavailable();
  }, {once: true});

  return () => {
    for (const texture of textures) texture.needsUpdate = true;
    requestRender();
  };
}
