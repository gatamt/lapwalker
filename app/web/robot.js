// The robots in 3D: the model's own shapes (viewer/model.json and mesh.bin from tools/export_viewer.py), moved
// on the GPU. Every robot is one instance of the same geometry. The vertex shader reads the robot's pose for two
// policy steps from a float texture (server.py pack_iteration), blends them and runs the forward kinematics of the
// model's body tree, so the CPU never touches a vertex.
import * as THREE from 'three';

// ------------------------------------------------------------------------------------------------- the model
export async function loadModel(run) {
  const model = await (await fetch(`/api/run/${run}/viewer/model.json`, { cache: 'no-store' })).json();
  const res = await fetch(`/api/run/${run}/viewer/mesh.bin`, { cache: 'no-store' });
  if (!res.ok) throw new Error(`mesh.bin: HTTP ${res.status}`);
  const bin = await res.arrayBuffer();
  if (bin.byteLength !== model.mesh.bytes) throw new Error(`mesh.bin has ${bin.byteLength} bytes, model.json says ${model.mesh.bytes}`);
  return { model, bin };
}

// The body tree as the shader needs it. Quaternions turn from MuJoCo's (w, x, y, z) into GLSL's (x, y, z, w).
// jointNames is the feed's joint order (meta.json); a body's hinge reads that column of the poses.
export function bodyTree(model, jointNames) {
  const bodies = model.bodies.map((b, i) => {
    const jointIndex = b.joint === null ? -1 : jointNames.indexOf(model.joints[b.joint]);
    if (i > 0 && jointIndex < 0) throw new Error(`the hinge of body ${b.name} is not among the feed's joints`);
    if (i > 0 && !(b.parent >= 0 && b.parent < i)) throw new Error(`body ${b.name}: its parent must come before it`);
    return { ...b, jointIndex, quatXYZW: [b.quat[1], b.quat[2], b.quat[3], b.quat[0]] };
  });
  // every body's chain from the first body below the root down to itself
  const chains = bodies.map((_, i) => {
    const chain = [];
    for (let k = i; k > 0; k = bodies[k].parent) chain.unshift(k);
    return chain;
  });
  return { bodies, chains, depth: Math.max(1, ...chains.map((c) => c.length)) };
}

const f = (x) => (Number.isInteger(x) ? x.toFixed(1) : x.toPrecision(9));
const vec = (a) => `vec${a.length}(${a.map(f).join(', ')})`;
const list = (type, items) => `${type}[${items.length}](${items.join(', ')})`;

// GLSL: the model's constants and fkBody(), which places one body from the root pose and the joint angles.
// The same steps as MuJoCo's mj_kinematics for a hinge: offset and rotate by the body's frame, then turn about the
// joint's axis by (angle - ref) while the joint's anchor stays where it is.
function fkGLSL(tree, joints) {
  const { bodies, chains, depth } = tree;
  const flat = chains.flatMap((c) => [...c, ...Array(depth - c.length).fill(-1)]);
  return `
const int NJ = ${Math.max(joints, 1)};
const int FK_DEPTH = ${depth};
const vec3 FK_POS[${bodies.length}] = ${list('vec3', bodies.map((b) => vec(b.pos)))};
const vec4 FK_QUAT[${bodies.length}] = ${list('vec4', bodies.map((b) => vec(b.quatXYZW)))};
const vec3 FK_ANCHOR[${bodies.length}] = ${list('vec3', bodies.map((b) => vec(b.anchor)))};
const vec3 FK_AXIS[${bodies.length}] = ${list('vec3', bodies.map((b) => vec(b.axis)))};
const float FK_REF[${bodies.length}] = ${list('float', bodies.map((b) => f(b.ref)))};
const int FK_JOINT[${bodies.length}] = ${list('int', bodies.map((b) => String(Math.max(b.jointIndex, 0))))};
const int FK_CHAIN[${flat.length}] = ${list('int', flat.map(String))};
vec4 qmul(vec4 a, vec4 b) { return vec4(a.w * b.xyz + b.w * a.xyz + cross(a.xyz, b.xyz), a.w * b.w - dot(a.xyz, b.xyz)); }
vec3 qrot(vec4 q, vec3 v) { vec3 c = cross(q.xyz, v); return v + 2.0 * (q.w * c + cross(q.xyz, c)); }
void fkBody(int body, vec3 rootPos, vec4 rootQuat, float J[NJ], out vec3 P, out vec4 Q) {
  P = rootPos;
  Q = rootQuat;
  for (int k = 0; k < FK_DEPTH; k++) {
    int i = FK_CHAIN[body * FK_DEPTH + k];
    if (i < 0) break;
    P += qrot(Q, FK_POS[i]);
    Q = qmul(Q, FK_QUAT[i]);
    vec3 anchor = P + qrot(Q, FK_ANCHOR[i]);
    float a = 0.5 * (J[FK_JOINT[i]] - FK_REF[i]);
    Q = qmul(Q, vec4(FK_AXIS[i] * sin(a), cos(a)));
    P = anchor - qrot(Q, FK_ANCHOR[i]);
  }
}`;
}

// ------------------------------------------------------------------------------------------------- shaders
// The pose texture: per robot-step `texels` RGBA texels. 0: root position and flags + 256 * colour code,
// 1: root quaternion (w, x, y, z), then the joint angles, four to a texel.
const POSE_GLSL = `
uniform highp sampler2D uPoseA, uPoseB;
uniform int uStepA, uStepB, uPerRow, uRows, uTexels;
uniform float uFrac;
ivec2 texel(int robot, int step, int k) { return ivec2((robot % uPerRow) * uTexels + k, step * uRows + robot / uPerRow); }
vec4 fetch(highp sampler2D tex, int robot, int step, int k) { return texelFetch(tex, texel(robot, step, k), 0); }
void readPose(highp sampler2D tex, int robot, int step, out vec3 p, out vec4 q, out float J[NJ]) {
  vec4 a = fetch(tex, robot, step, 0);
  vec4 b = fetch(tex, robot, step, 1);
  p = a.xyz;
  q = normalize(vec4(b.yzw, b.x));
  for (int j = 0; j < NJ; j++) J[j] = fetch(tex, robot, step, 2 + j / 4)[j % 4];
}
int flagsOf(highp sampler2D tex, int robot, int step) { return int(fetch(tex, robot, step, 0).w); }
// the two steps blended: a robot whose step B starts a new episode holds step A, then jumps
float blend(int flagsB) { return (flagsB & 4) != 0 ? 0.0 : uFrac; }
`;

function robotVertex(tree, joints) {
  return `
precision highp float;
precision highp int;
uniform mat4 modelViewMatrix, projectionMatrix;
uniform int uFollow;
in vec3 position;
in vec3 normal;
in vec3 color;
in float bodyId;
in float aRobot;
out vec3 vNormal;
out vec3 vViewNormal;
out vec3 vViewPos;
out vec3 vColor;
flat out int vCode;
flat out int vFollow;
${fkGLSL(tree, joints)}
${POSE_GLSL}
void main() {
  int r = int(aRobot + 0.5);
  int flagsA = flagsOf(uPoseA, r, uStepA);
  int flagsB = flagsOf(uPoseB, r, uStepB);
  if (((flagsA | flagsB) & 128) != 0) { gl_Position = vec4(0.0, 0.0, 2.0, 1.0); return; }  // numbers not finite: not drawn
  vec3 pA, pB; vec4 qA, qB; float jA[NJ], jB[NJ], J[NJ];
  readPose(uPoseA, r, uStepA, pA, qA, jA);
  readPose(uPoseB, r, uStepB, pB, qB, jB);
  float t = blend(flagsB);
  if (dot(qA, qB) < 0.0) qB = -qB;
  for (int j = 0; j < NJ; j++) J[j] = mix(jA[j], jB[j], t);
  vec3 P; vec4 Q;
  fkBody(int(bodyId + 0.5), mix(pA, pB, t), normalize(mix(qA, qB, t)), J, P, Q);
  vec3 world = P + qrot(Q, position);
  vNormal = qrot(Q, normal);
  vColor = color;
  vCode = flagsA / 256;
  vFollow = r == uFollow ? 1 : 0;
  vec4 view = modelViewMatrix * vec4(world, 1.0);
  vViewPos = view.xyz;
  vViewNormal = mat3(modelViewMatrix) * vNormal;
  gl_Position = projectionMatrix * view;
}`;
}

// colours of the codes the server gives every robot-step (server.py colour_codes)
export const CODE_COLOURS = { good: [0.25, 0.80, 0.42], failed: [0.95, 0.27, 0.22], timeout: [0.98, 0.72, 0.18], followed: [0.40, 0.78, 1.0] };
const glslColour = (c) => `vec3(${c.map((x) => x.toFixed(3)).join(', ')})`;

const ROBOT_FRAGMENT = `
precision highp float;
precision highp int;
uniform vec3 uLight;
in vec3 vNormal;
in vec3 vViewNormal;
in vec3 vViewPos;
in vec3 vColor;
flat in int vCode;
flat in int vFollow;
out vec4 fragColor;
void main() {
  vec3 n = normalize(vNormal);
  vec3 base = vColor;
  if (vCode == 1) base = mix(base, ${glslColour(CODE_COLOURS.good)}, 0.6);
  else if (vCode == 2) base = mix(base, ${glslColour(CODE_COLOURS.failed)}, 0.75);
  else if (vCode == 3) base = mix(base, ${glslColour(CODE_COLOURS.timeout)}, 0.75);
  if (vFollow == 1) base = mix(base, ${glslColour(CODE_COLOURS.followed)}, 0.55);
  float diffuse = max(dot(n, uLight), 0.0);
  float sky = 0.55 + 0.45 * n.z;
  float shine = pow(max(dot(normalize(vViewNormal), normalize(-vViewPos)), 0.0), 16.0);  // a faint headlight
  fragColor = vec4(base * (0.26 + 0.30 * sky + 0.58 * diffuse) + 0.05 * shine, 1.0);
}`;

export function robotMaterial(tree, joints, uniforms) {
  return new THREE.RawShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: robotVertex(tree, joints),
    fragmentShader: ROBOT_FRAGMENT,
    uniforms,
  });
}

// ------------------------------------------------------------------------------------------------- geometry
// Two levels of detail with the same attributes: the model's own shapes, and one box per shape (12 triangles)
// for robots far away when there are too many triangles to draw every robot in full. Colours stay in sRGB, as
// the model gives them: the shaders write them straight to the screen.
export function meshBuffers(model, bin) {
  const m = model.mesh;
  const n = m.vertices;
  const position = new Float32Array(bin, m.position_f32x3[0], m.position_f32x3[1]).slice();
  const n8 = new Int8Array(bin, m.normal_i8x4[0], m.normal_i8x4[1]);
  const extra = new Uint8Array(bin, m.colour_body_u8x4[0], m.colour_body_u8x4[1]);
  const normal = new Float32Array(3 * n), color = new Float32Array(3 * n), bodyId = new Float32Array(n);
  for (let i = 0; i < n; i++) {
    for (let k = 0; k < 3; k++) {
      normal[3 * i + k] = n8[4 * i + k] / 127;
      color[3 * i + k] = extra[4 * i + k] / 255;
    }
    bodyId[i] = extra[4 * i + 3];
  }
  const index = new Uint32Array(bin, m.index_u32[0], m.index_u32[1]).slice();
  return { position, normal, color, bodyId, index };
}

export function boxBuffers(model) {
  const parts = model.boxes.map((b) => {
    const g = new THREE.BoxGeometry(2 * b.half[0], 2 * b.half[1], 2 * b.half[2]);
    g.applyQuaternion(new THREE.Quaternion(b.quat[1], b.quat[2], b.quat[3], b.quat[0]));
    g.translate(b.centre[0], b.centre[1], b.centre[2]);
    return { g, b };
  });
  const vertices = parts.reduce((s, p) => s + p.g.attributes.position.count, 0);
  const indices = parts.reduce((s, p) => s + p.g.index.count, 0);
  const out = { position: new Float32Array(3 * vertices), normal: new Float32Array(3 * vertices), color: new Float32Array(3 * vertices),
    bodyId: new Float32Array(vertices), index: new Uint32Array(indices) };
  let v = 0, i = 0;
  for (const { g, b } of parts) {
    const count = g.attributes.position.count;
    out.position.set(g.attributes.position.array, 3 * v);
    out.normal.set(g.attributes.normal.array, 3 * v);
    for (let k = 0; k < count; k++) {
      out.color.set(b.colour, 3 * (v + k));
      out.bodyId[v + k] = b.body;
    }
    for (let k = 0; k < g.index.count; k++) out.index[i + k] = g.index.array[k] + v;
    v += count;
    i += g.index.count;
    g.dispose();
  }
  return out;
}

// one level as an instanced geometry; aRobot holds which robot each instance draws
export function instancedGeometry(buf, capacity) {
  const g = new THREE.InstancedBufferGeometry();
  g.setAttribute('position', new THREE.BufferAttribute(buf.position, 3));
  g.setAttribute('normal', new THREE.BufferAttribute(buf.normal, 3));
  g.setAttribute('color', new THREE.BufferAttribute(buf.color, 3));
  g.setAttribute('bodyId', new THREE.BufferAttribute(buf.bodyId, 1));
  g.setIndex(new THREE.BufferAttribute(buf.index, 1));
  const robot = new THREE.InstancedBufferAttribute(new Float32Array(Math.max(capacity, 1)), 1);
  robot.setUsage(THREE.DynamicDrawUsage);
  g.setAttribute('aRobot', robot);
  g.instanceCount = 0;
  return g;
}

// ------------------------------------------------------------------------------------------------- floor
// A large plane with a grid every 0.5 m, 2.5 m and 25 m. Lines closer than a few pixels fade out.
export function floorMesh() {
  const material = new THREE.RawShaderMaterial({
    glslVersion: THREE.GLSL3,
    vertexShader: `
precision highp float;
uniform mat4 modelMatrix, viewMatrix, projectionMatrix;
in vec3 position;
out vec2 vXY;
void main() { vec4 w = modelMatrix * vec4(position, 1.0); vXY = w.xy; gl_Position = projectionMatrix * viewMatrix * w; }`,
    fragmentShader: `
precision highp float;
in vec2 vXY;
out vec4 fragColor;
float grid(vec2 p, float spacing) {
  vec2 q = p / spacing;
  vec2 w = fwidth(q);
  vec2 g = abs(fract(q - 0.5) - 0.5) / max(w, 1e-6);
  return (1.0 - clamp(min(g.x, g.y), 0.0, 1.0)) * clamp(1.0 - 5.0 * max(w.x, w.y), 0.0, 1.0);
}
void main() {
  vec3 col = vec3(0.155, 0.175, 0.205);
  col = mix(col, vec3(0.22, 0.245, 0.28), grid(vXY, 0.5));
  col = mix(col, vec3(0.30, 0.335, 0.38), grid(vXY, 2.5));
  col = mix(col, vec3(0.36, 0.40, 0.46), grid(vXY, 25.0));
  fragColor = vec4(col, 1.0);
}`,
    polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1,
  });
  const floor = new THREE.Mesh(new THREE.PlaneGeometry(8000, 8000), material);
  floor.frustumCulled = false;
  floor.renderOrder = -1;
  return floor;
}

// ------------------------------------------------------------------------------------------------- the same maths on the CPU
// For picking a robot with the mouse and for the camera that follows one: only the root body is needed.
export function rootAt(frames, robot, step, out) {
  const at = (step * frames.rows * frames.perRow + robot) * frames.texels * 4;
  out[0] = frames.texture[at];
  out[1] = frames.texture[at + 1];
  out[2] = frames.texture[at + 2];
  return out;
}

export function flagsAt(frames, robot, step) {
  return frames.texture[(step * frames.rows * frames.perRow + robot) * frames.texels * 4 + 3] | 0;
}
