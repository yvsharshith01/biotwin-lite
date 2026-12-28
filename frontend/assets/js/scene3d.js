/**
 * BioTwin-Lite 3D Six-Channel Wavefront Ribbon Sculpture (Three.js + Fallback)
 *
 * Renders 6 parallel glowing 3D time-series curves floating in perspective space
 * (one ribbon per telemetry channel) with a live vertical scan-plane at `stepIdx`.
 */

export class BioTwinScene3D {
  constructor(container) {
    this.container = container;
    this.channelsArr = []; // 6 arrays of normalized values
    this.anomalyMask = [];
    this.stepIdx = 120;
    this.divergence = 0;
    this.rotX = 0.44;
    this.rotY = -0.62;
    this.zoom = 1.0;
    this.dragging = false;
    this.lastMouse = { x: 0, y: 0 };
    this.useThree = typeof window.THREE !== "undefined";

    this._initPointer();
    if (this.useThree) this._initThree();
    else this._initFallback();
    this._animate();
  }

  _initPointer() {
    this.container.addEventListener("pointerdown", (e) => { this.dragging = true; this.lastMouse = { x: e.clientX, y: e.clientY }; });
    window.addEventListener("pointerup", () => { this.dragging = false; });
    window.addEventListener("pointermove", (e) => {
      if (!this.dragging) return;
      this.rotY += (e.clientX - this.lastMouse.x) * 0.008;
      this.rotX = Math.max(0.12, Math.min(1.15, this.rotX + (e.clientY - this.lastMouse.y) * 0.008));
      this.lastMouse = { x: e.clientX, y: e.clientY };
    });
    this.container.addEventListener("wheel", (e) => {
      e.preventDefault(); this.zoom = Math.max(0.65, Math.min(1.65, this.zoom - e.deltaY * 0.0008));
    }, { passive: false });
  }

  _initThree() {
    const THREE = window.THREE;
    const w = this.container.clientWidth || 720;
    const h = this.container.clientHeight || 390;

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(42, w / h, 0.1, 100);
    this.camera.position.set(0, 1.5, 5.2);
    this.camera.lookAt(0, 0, 0);

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setSize(w, h);
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.container.innerHTML = "";
    this.container.appendChild(this.renderer.domElement);

    this.root = new THREE.Group();
    this.scene.add(this.root);

    const floor = new THREE.GridHelper(4.2, 14, 0xc2410c, 0xe2d8c9);
    floor.position.y = -0.55;
    this.root.add(floor);

    const palette = [0xc2410c, 0x3730a3, 0x3f6212, 0x0f766e, 0x7c2d12, 0x4338ca];
    this.ribbons = palette.map((col) => {
      const line = new THREE.Line(new THREE.BufferGeometry(), new THREE.LineBasicMaterial({ color: col }));
      this.root.add(line);
      return line;
    });

    this.scanPlane = new THREE.Mesh(
      new THREE.PlaneGeometry(0.03, 1.5),
      new THREE.MeshBasicMaterial({ color: 0xc2410c, side: THREE.DoubleSide, transparent: true, opacity: 0.45 })
    );
    this.scanPlane.rotation.y = Math.PI / 2;
    this.root.add(this.scanPlane);

    window.addEventListener("resize", () => {
      if (!this.renderer) return;
      const nw = this.container.clientWidth || 720, nh = this.container.clientHeight || 390;
      this.camera.aspect = nw / nh; this.camera.updateProjectionMatrix(); this.renderer.setSize(nw, nh);
    });
  }

  _initFallback() {
    this.canvas = document.createElement("canvas");
    this.canvas.style.width = "100%"; this.canvas.style.height = "100%";
    this.container.innerHTML = ""; this.container.appendChild(this.canvas);
  }

  updateState({ channelsObj, anomalyMask, stepIdx, divergence }) {
    if (channelsObj) {
      this.channelsArr = Object.values(channelsObj).map((ch) => {
        const obs = ch.observed;
        const mn = Math.min(...obs), mx = Math.max(...obs);
        const sp = Math.max(mx - mn, 1e-3);
        return obs.map((v) => ((v - mn) / sp) * 0.9 - 0.35);
      });
    }
    if (anomalyMask) this.anomalyMask = anomalyMask;
    if (stepIdx !== undefined) this.stepIdx = stepIdx;
    if (divergence !== undefined) this.divergence = divergence;

    if (this.useThree && this.ribbons && this.channelsArr.length === 6) {
      const THREE = window.THREE;
      const tMax = Math.max(this.channelsArr[0].length - 1, 1);
      this.channelsArr.forEach((arr, rIdx) => {
        const z = -1.15 + (rIdx / 5) * 2.30;
        const pts = [];
        for (let i = 0; i < arr.length; i += 2) {
          const x = -1.9 + (i / tMax) * 3.8;
          pts.push(new THREE.Vector3(x, arr[i], z));
        }
        this.ribbons[rIdx].geometry.dispose();
        this.ribbons[rIdx].geometry = new THREE.BufferGeometry().setFromPoints(pts);
      });
      this.scanPlane.position.x = -1.9 + (this.stepIdx / tMax) * 3.8;
    }
  }

  _animate() {
    requestAnimationFrame(() => this._animate());
    if (this.useThree && this.renderer) {
      this.root.rotation.x = this.rotX - 0.25;
      this.root.rotation.y = this.rotY;
      this.camera.position.z = 5.2 / this.zoom;
      this.renderer.render(this.scene, this.camera);
    } else if (this.canvas) {
      this._renderFallback();
    }
  }

  _renderFallback() {
    const w = (this.canvas.width = this.container.clientWidth || 720);
    const h = (this.canvas.height = this.container.clientHeight || 390);
    const ctx = this.canvas.getContext("2d");
    ctx.clearRect(0, 0, w, h);
    if (!this.channelsArr.length) return;
    const cx = w / 2, cy = h * 0.52, sc = Math.min(w, h) * 0.28 * this.zoom;
    const cosY = Math.cos(this.rotY), sinY = Math.sin(this.rotY);
    const cosX = Math.cos(this.rotX), sinX = Math.sin(this.rotX);
    const proj = (x, y, z) => {
      const x1 = x * cosY - z * sinY, z1 = x * sinY + z * cosY;
      const y2 = y * cosX - z1 * sinX, z2 = y * sinX + z1 * cosX;
      const p = 4.2 / (4.2 + z2);
      return [cx + x1 * sc * p, cy - y2 * sc * p];
    };
    const cols = ["#c2410c", "#3730a3", "#3f6212", "#0f766e", "#7c2d12", "#4338ca"];
    this.channelsArr.forEach((arr, rIdx) => {
      const z = -1.15 + (rIdx / 5) * 2.3;
      ctx.strokeStyle = cols[rIdx % cols.length]; ctx.lineWidth = 1.8; ctx.beginPath();
      for (let i = 0; i < arr.length; i += 2) {
        const [px, py] = proj(-1.9 + (i / (arr.length - 1)) * 3.8, arr[i], z);
        if (i === 0) ctx.moveTo(px, py); else ctx.lineTo(px, py);
      }
      ctx.stroke();
    });
  }
}
