// CiteBridge's signature scene.
//
// A stack of library index cards (Zotero) on the left, an open notebook (Gemini
// Notebook) on the right, and a gold arc between them. Small cards travel the arc
// both ways: sources going out, imports and notes coming back.
//
// mount(THREE, canvas, { variant: "hero" | "emblem" })
//   hero   — large, on the navy splash panel, follows the pointer
//   emblem — small, on the cream app header, slow idle motion only
//
// Respects prefers-reduced-motion (renders one still frame) and pauses when hidden.

export function mount(THREE, canvas, opts = {}) {
  const hero = (opts.variant || "hero") === "hero";
  const reduce = window.matchMedia("(prefers-reduced-motion: reduce)").matches;

  const NAVY = 0x1a3a5c, BLUE = 0x2c5282, GOLD = 0xd4a84b, GOLD_WARM = 0xe8d5a0,
        CREAM = 0xf0ead6, PAPER = 0xf8f5ed, WHITE = 0xffffff;
  const C = hero
    ? { card: CREAM, tab: GOLD, page: PAPER, pageEdge: GOLD_WARM, out: PAPER, back: GOLD, arc: GOLD, arcBack: GOLD_WARM }
    : { card: NAVY, tab: GOLD, page: WHITE, pageEdge: NAVY, out: NAVY, back: GOLD, arc: GOLD, arcBack: GOLD_WARM };

  const renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(hero ? 32 : 26, 1, 0.1, 100);
  const baseZ = hero ? 12 : 10.5;

  scene.add(new THREE.HemisphereLight(0xfff6e0, 0x0d2137, hero ? 1.25 : 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, hero ? 1.4 : 1.1);
  sun.position.set(4, 7, 6);
  scene.add(sun);

  const world = new THREE.Group();
  scene.add(world);

  // ── Zotero: a stack of index cards, a few with gold tabs ──
  const library = new THREE.Group();
  library.position.set(-3.1, -0.55, 0);
  const cardGeo = new THREE.BoxGeometry(1.8, 0.075, 1.2);
  const tabGeo = new THREE.BoxGeometry(0.32, 0.076, 0.16);
  const cardMat = new THREE.MeshStandardMaterial({ color: C.card, roughness: 0.9 });
  const tabMat = new THREE.MeshStandardMaterial({ color: C.tab, roughness: 0.6, metalness: 0.15 });
  for (let i = 0; i < 13; i++) {
    const card = new THREE.Mesh(cardGeo, cardMat);
    card.position.y = i * 0.105;
    card.rotation.y = Math.sin(i * 1.7) * 0.07;
    library.add(card);
    if (i % 3 === 1) {
      const tab = new THREE.Mesh(tabGeo, tabMat);
      tab.position.set(-0.6 + ((i * 0.37) % 1.2), 0, -0.66);
      card.add(tab);
    }
  }
  world.add(library);

  // ── Gemini Notebook: pages fanning open from a spine ──
  const book = new THREE.Group();
  book.position.set(2.45, -0.5, 0);
  const pageGeo = new THREE.BoxGeometry(1.55, 0.02, 1.95);
  pageGeo.translate(0.775, 0, 0);                 // hinge on the spine (local x = 0)
  const pageMat = new THREE.MeshStandardMaterial({ color: C.page, roughness: 0.95, side: THREE.DoubleSide });
  const edgeMat = new THREE.LineBasicMaterial({ color: C.pageEdge, transparent: true, opacity: hero ? 0.55 : 0.8 });
  const pageEdges = new THREE.EdgesGeometry(pageGeo);
  const pages = [];
  for (let i = 0; i < 9; i++) {
    const page = new THREE.Mesh(pageGeo, pageMat);
    page.add(new THREE.LineSegments(pageEdges, edgeMat));
    page.userData.base = 0.04 + i * 0.075;
    page.rotation.z = page.userData.base;
    book.add(page);
    pages.push(page);
  }
  world.add(book);

  // ── The bridge: outgoing arc and a fainter return arc ──
  const V = (x, y, z) => new THREE.Vector3(x, y, z);
  const outArc = new THREE.QuadraticBezierCurve3(V(-3.1, 1.05, 0), V(-0.2, 3.15, 0), V(2.9, 1.0, 0));
  const backArc = new THREE.QuadraticBezierCurve3(V(2.8, 0.75, 0.45), V(-0.2, 2.25, 0.7), V(-3.0, 0.8, 0.45));
  world.add(new THREE.Mesh(new THREE.TubeGeometry(outArc, 96, hero ? 0.024 : 0.04, 8),
                           new THREE.MeshBasicMaterial({ color: C.arc })));
  world.add(new THREE.Mesh(new THREE.TubeGeometry(backArc, 96, hero ? 0.014 : 0.026, 8),
                           new THREE.MeshBasicMaterial({ color: C.arcBack, transparent: true, opacity: 0.6 })));

  // ── Travellers: tiny cards riding the arcs ──
  const travGeo = hero ? new THREE.BoxGeometry(0.46, 0.05, 0.32) : new THREE.BoxGeometry(0.5, 0.08, 0.36);
  const travellers = [];
  const addTravellers = (curve, n, color, speed) => {
    const mat = new THREE.MeshStandardMaterial({ color, roughness: 0.7 });
    for (let i = 0; i < n; i++) {
      const m = new THREE.Mesh(travGeo, mat);
      world.add(m);
      travellers.push({ m, curve, t: i / n, speed });
    }
  };
  addTravellers(outArc, hero ? 5 : 3, C.out, 0.07);
  addTravellers(backArc, hero ? 3 : 2, C.back, 0.05);

  const tmp = new THREE.Vector3();
  const placeTravellers = (dt) => {
    for (const tr of travellers) {
      tr.t = (tr.t + tr.speed * dt) % 1;
      const p = tr.curve.getPointAt(tr.t);
      tr.m.position.copy(p);
      tr.m.lookAt(tmp.copy(p).add(tr.curve.getTangentAt(tr.t)));
      const s = Math.max(0.001, Math.sin(Math.PI * tr.t));  // grow out of / into the stacks
      tr.m.scale.setScalar(s);
    }
  };

  // ── Size, pointer, loop ──
  const resize = () => {
    const w = canvas.clientWidth || canvas.parentElement.clientWidth;
    const h = canvas.clientHeight || canvas.parentElement.clientHeight;
    if (!w || !h) return;
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    // Frame the whole scene (stacks at y≈-0.5, arc peak at y≈2.1) at any aspect ratio.
    const fitW = hero ? 9.3 : 9.0, fitH = hero ? 4.6 : 3.4;
    const tanHalf = Math.tan((camera.fov * Math.PI) / 360);
    const dist = Math.max(fitH / (2 * tanHalf), fitW / (2 * tanHalf * camera.aspect));
    camera.position.set(0, hero ? 3.1 : 1.55, Math.max(baseZ * (hero ? 1 : 0.6), dist));
    camera.lookAt(0, hero ? 0.8 : 0.85, 0);
    camera.updateProjectionMatrix();
  };
  new ResizeObserver(resize).observe(canvas.parentElement);
  resize();

  let px = 0, py = 0, rx = 0, ry = 0;
  if (hero) {
    window.addEventListener("pointermove", (e) => {
      px = (e.clientX / window.innerWidth) * 2 - 1;
      py = (e.clientY / window.innerHeight) * 2 - 1;
    });
  }

  const clock = new THREE.Clock();
  const frame = () => {
    const dt = Math.min(clock.getDelta(), 0.05);
    const time = clock.elapsedTime;
    ry += ((hero ? px * 0.28 : 0) + Math.sin(time * 0.17) * 0.16 - ry) * 0.04;
    rx += ((hero ? py * 0.07 : 0) - rx) * 0.04;
    world.rotation.set(rx, ry - 0.12, 0);
    pages.forEach((p, i) => { p.rotation.z = p.userData.base + Math.sin(time * 0.6 + i * 0.35) * 0.035; });
    placeTravellers(dt);
    renderer.render(scene, camera);
  };

  if (reduce) {
    placeTravellers(0.0);
    travellers.forEach((tr, i) => { tr.t = (i + 0.5) / travellers.length; });
    placeTravellers(0.0);
    world.rotation.set(0, -0.12, 0);
    renderer.render(scene, camera);
    return;
  }
  renderer.setAnimationLoop(() => { if (!document.hidden) frame(); });
}
