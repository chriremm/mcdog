// The robot as line drawing (shared by the hero view in main.js and the sim views in sim.js):
// fixed edges + view-dependent contours of round parts, per link, on the URDF kinematic tree.
import * as THREE from "three";

const coarse = matchMedia("(pointer: coarse)").matches;

// Theme of the 3D view, shared by every line material: uLight 0 = white lines added onto black
// (they glow where they overlap), 1 = ink lines drawn over cream (the light page, style.css).
// One blend for both: out = c*a + dst*(1 - a*uLight) with premultiplied c*a, so it fades smoothly
// from additive to normal blending.
export const INK = new THREE.Color(0x1d1a16), CREAM = new THREE.Color(0xf3eee3), BLACK = new THREE.Color(0x000000);
export const themeU = { uLight: { value: 0 }, uInk: { value: INK } };
export const LINE_BLEND = {
  transparent: true, depthWrite: false, depthTest: false,
  blending: THREE.CustomBlending, blendEquation: THREE.AddEquation,
  blendSrc: THREE.OneFactor, blendDst: THREE.OneMinusSrcAlphaFactor,
};
// fragment helper: the tint (white, or the green / red highlights) in the current theme
export const INK_GLSL = `
  uniform float uLight; uniform vec3 uInk;
  vec4 themed(vec3 tint, float a) {
    float sat = max(tint.r, max(tint.g, tint.b)) - min(tint.r, min(tint.g, tint.b));
    vec3 c = mix(tint, mix(uInk, tint * 0.7, sat), uLight);
    a *= 1.0 + 0.5 * uLight;                     // ink on cream needs a little more
    return vec4(c * a, a * uLight);
  }`;


export function buildRobot(model, edges, body) {
  // the fixed edges; overlapping edges glow in the dark theme: the X-ray look
  const edgeMaterial = () => new THREE.ShaderMaterial({
    uniforms: { uColor: { value: new THREE.Color(0xffffff) },
                uOpacity: { value: coarse ? 0.32 : 0.24 },   // phones: fewer pixels per line, brighter
                ...themeU },
    vertexShader: "void main() { gl_Position = projectionMatrix * modelViewMatrix * vec4(position, 1.0); }",
    fragmentShader: `${INK_GLSL}
      uniform vec3 uColor; uniform float uOpacity;
      void main() { gl_FragColor = themed(uColor, uOpacity); }`,
    ...LINE_BLEND,
  });
  // contour of round parts: one line segment per curved triangle, found in the vertex shader.
  // g = n·v at the three corners (smoothed normal, view direction); the outline runs where g
  // changes sign, linearly interpolated along the triangle's edges. Both vertices of the segment
  // get the same triangle (instanced) and pick the first / second crossing; triangles without a
  // crossing collapse to a point. Neighbouring triangles share their crossings, so the outline is
  // one continuous line that glides over the surface while the view turns, no popping edges.
  // Normals live in the unscaled link frame; the object's scale is the int16 bbox, so they are
  // scaled by `half` first and the normal matrix (which contains 1/half) brings them back.
  const contourVS = `
    attribute vec3 p0; attribute vec3 p1; attribute vec3 p2;
    attribute vec3 m0; attribute vec3 m1; attribute vec3 m2;
    uniform vec3 uHalf;
    float g(vec3 m, vec3 mv) { return dot(normalize(normalMatrix * (m * uHalf)), normalize(-mv)); }
    void main() {
      vec3 a = (modelViewMatrix * vec4(p0, 1.0)).xyz;
      vec3 b = (modelViewMatrix * vec4(p1, 1.0)).xyz;
      vec3 c = (modelViewMatrix * vec4(p2, 1.0)).xyz;
      float ga = g(m0, a), gb = g(m1, b), gc = g(m2, c);
      bool sa = ga >= 0.0, sb = gb >= 0.0, sc = gc >= 0.0;
      vec3 ab = mix(a, b, ga / (ga - gb));
      vec3 bc = mix(b, c, gb / (gb - gc));
      vec3 ca = mix(c, a, gc / (gc - ga));
      vec3 q;
      bool second = position.x > 0.5;
      if (sa == sb && sb == sc) q = a;                     // no outline here: collapse
      else if (sa == sb) q = second ? ca : bc;
      else if (sb == sc) q = second ? ca : ab;
      else q = second ? bc : ab;
      gl_Position = projectionMatrix * vec4(q, 1.0);
    }`;
  const contourFS = `${INK_GLSL}
    uniform vec3 uColor; uniform float uOpacity;
    void main() { gl_FragColor = themed(uColor, uOpacity); }`;
  const contourMaterial = (half) => new THREE.ShaderMaterial({
    uniforms: { uHalf: { value: new THREE.Vector3().fromArray(half) },
                uColor: { value: new THREE.Color(0xffffff) },
                uOpacity: { value: coarse ? 0.5 : 0.42 },
                ...themeU },
    vertexShader: contourVS,
    fragmentShader: contourFS,
    ...LINE_BLEND,
  });
  const links = {};
  for (const [name, info] of Object.entries(model.links)) {
    const g = new THREE.Group();
    g.name = name;
    g.userData.mats = [];                     // own materials: a leg can light up on its own
    if (info) {
      const arr = new Int16Array(edges, info.offset, info.segments * 6);
      const geo = new THREE.BufferGeometry();
      geo.setAttribute("position", new THREE.Int16BufferAttribute(arr, 3, true));
      const lm = edgeMaterial();
      g.userData.mats.push({ mat: lm, base: lm.uniforms.uOpacity.value });
      const lines = new THREE.LineSegments(geo, lm);
      lines.position.fromArray(info.center);   // dequantize on the GPU: bbox centre and half size
      lines.scale.fromArray(info.half);
      lines.frustumCulled = false;
      g.add(lines);
      const ct = info.contour;
      if (ct && ct.triangles) {
        const cg = new THREE.InstancedBufferGeometry();
        cg.setAttribute("position", new THREE.Float32BufferAttribute([0, 0, 0, 1, 0, 0], 3));
        const pos = new THREE.InstancedInterleavedBuffer(new Int16Array(edges, ct.pos, ct.triangles * 9), 9);
        const nrm = new THREE.InstancedInterleavedBuffer(new Int8Array(edges, ct.nrm, ct.triangles * 9), 9);
        for (let k = 0; k < 3; k++) {
          cg.setAttribute(`p${k}`, new THREE.InterleavedBufferAttribute(pos, 3, 3 * k, true));
          cg.setAttribute(`m${k}`, new THREE.InterleavedBufferAttribute(nrm, 3, 3 * k, true));
        }
        cg.instanceCount = ct.triangles;
        const cm = contourMaterial(info.half);
        g.userData.mats.push({ mat: cm, base: cm.uniforms.uOpacity.value });
        const outline = new THREE.LineSegments(cg, cm);
        outline.position.fromArray(info.center);
        outline.scale.fromArray(info.half);
        outline.frustumCulled = false;
        g.add(outline);
      }
    }
    links[name] = g;
  }
  const joints = {};
  for (const j of model.joints) {
    const frame = new THREE.Group();          // fixed joint origin in the parent link
    frame.position.fromArray(j.xyz);
    frame.quaternion.setFromEuler(new THREE.Euler(j.rpy[0], j.rpy[1], j.rpy[2], "ZYX"));
    const motion = new THREE.Group();         // rotates about the joint axis
    frame.add(motion);
    motion.add(links[j.child]);
    links[j.parent].add(frame);
    if (j.type === "revolute" || j.type === "continuous")
      joints[j.name] = { name: j.name, group: motion, frame, child: j.child, limit: j.limit,
                         axis: new THREE.Vector3().fromArray(j.axis).normalize() };
  }
  body.add(links[model.root]);
  return { joints, links };
}
