// One convex shape against another (cylinders and convex meshes).
//
// MuJoCo's native convex collision, ported from the C source of MuJoCo 3.12.0 (Apache-2.0, DeepMind):
// engine_collision_gjk.c (gjk, gjkIntersect, polytope2/3/4, epa, multicontact, polygonClip) and
// engine_collision_convex.c (the support functions, mjc_penetration). GJK decides whether two shapes
// overlap, EPA finds how deep and along which direction, and for two meshes lying face to face (or
// edge to face) the faces are clipped against each other, which gives up to four contact points, each
// with its own depth. The C functions' names are kept in the comments. Their order of operations,
// tolerances and tie rules are kept as they are, because they decide which contacts the physics makes;
// the float build uses the values MuJoCo itself uses in single precision (mjUSESINGLE).
//
// Included by mjm_core.h. One pair is tested at a time, so the larger scratch arrays (the expanding
// polytope, the clipped polygons) live once per world in the working memory.

#ifndef MJM_CCD_H
#define MJM_CCD_H

#ifndef MJM_MULTICCD  // written by tools/compile_model.py from the model's multiccd flag
#define MJM_MULTICCD 1
#endif

#ifdef MJM_DOUBLE
#define MJM_MAX_LIMIT MJM_R(1.7976931348623157e308)  // mjMAX_LIMIT
#define MJM_MINDIST2 MJM_R(1e-30)   // smallest squared distance of a starting polytope's face from the origin
#define MJM_MINDIST3 MJM_R(1e-30)
#define MJM_MINDIST4 MJM_R(1e-30)
#define MJM_MINEPATOL MJM_R(1e-15)  // EPA tolerance for two meshes
#define MJM_EPA_SLACK MJM_R(1e-10)  // how far below EPA's first face its first new point may lie before the pair is dropped
#else
#define MJM_MAX_LIMIT MJM_R(3.402823466e38)
#define MJM_MINDIST2 MJM_R(1e-10)
#define MJM_MINDIST3 MJM_R(1e-10)
#define MJM_MINDIST4 MJM_R(1e-17)
#define MJM_MINEPATOL MJM_R(1e-7)
// The two below are not MuJoCo's: its C code has the double values written out (1e-10, and 1e-15 in horizonRec).
// In float, rounding alone moves a point by about 2e-8 m relative to a face, so with those values a face that
// EPA's first point lies exactly in (two flat faces against each other) would be dropped or seen at random.
#define MJM_EPA_SLACK MJM_R(1e-6)
#define MJM_SEES_HEIGHT2 MJM_R(4e-14)  // a point is above a face from 2e-7 m (squared)
#endif
#define MJM_MINVAL2 MJM_R(1e-30)
#define MJM_MAXVAL2 MJM_R(1e20)
#define MJM_FACE_TOL MJM_R(0.996)   // two faces count as facing each other (about 5.1 degrees)
#define MJM_EDGE_TOL MJM_R(0.0888)  // an edge counts as lying in a face
#define MJM_HILLCLIMB_MIN 10        // meshes with fewer vertices are searched vertex by vertex

// a shape placed in the world (mjCCDObj)
struct MjmShape {
  V3 pos;
  M3 rot;
  real radius, halflen;  // cylinder
  int cylinder;          // 1 cylinder, 0 convex mesh
  int vertadr, vertnum, graphadr, polyadr, polynum, extadr;  // mesh: where its tables start
  int vertindex, meshindex;  // where the last support search ended: mesh vertex, and its number in the hull graph
};
// a point of the difference of the two shapes (Vertex)
struct MjmVertex {
  V3 vert, vert1, vert2;  // vert1 on shape 1, vert2 on shape 2, vert = vert1 - vert2
  int index1, index2;     // their mesh vertices (-1 for a cylinder)
};
struct MjmL4 { real v[4]; };  // weights of a simplex's corners
// what the test leaves (mjCCDStatus)
struct MjmCcd {
  int separated, nx, nsimplex, iterations;
  real dist[4];
  V3 x1[4], x2[4];  // witness points on shape 1 and 2; before GJK the first pair holds the starting guess
  MjmVertex simplex[4];
};
// the expanding polytope; its vertices, faces and candidate list are in the working memory
struct MjmPoly {
  int nverts, nfaces, nmap, nedges;
  V3 center, w;
};

static inline real v_at(V3 v, int i) { return i == 0 ? v.x : (i == 1 ? v.y : v.z); }
static inline V3 v_neg(V3 a) { return mk3(-a.x, -a.y, -a.z); }
static inline real mjm_det3(V3 a, V3 b, V3 cc) { return v_dot(a, v_cross(b, cc)); }
static inline V3 mjm_normalize(V3 a) {  // mju_normalize3
  real n = v_norm(a);
  if (n < MJM_MINVAL) return mk3(1, 0, 0);
  return a * (1 / n);
}
static inline int mjm_same_sign(real a, real b) {  // sameSign2
  if (a > 0 && b > 0) return 1;
  if (a < 0 && b < 0) return -1;
  return 0;
}

// ---------------------------------------------------------------- support points

// mjc_cylinderSupport, mjc_meshSupport, mjc_hillclimbSupport: the point of a shape furthest along dir.
// Meshes: climb along the hull's edges, starting from the better of where the last search ended and
// the mesh's stored seed for this direction (one of 27); small meshes are searched vertex by vertex.
static V3 mjm_support(MjmCtx c, MJM_THR MjmShape &g, V3 dir) {
  V3 ld = m_tmulv(g.rot, dir);
  V3 res;
  if (g.cylinder) {
    real n2 = ld.x * ld.x + ld.y * ld.y;
    real scl = n2 >= MJM_MINVAL2 ? g.radius / sqrt(n2) : MJM_R(0);
    res = mk3(scl * ld.x, scl * ld.y, ld.z >= 0 ? g.halflen : -g.halflen);
  } else {
    MJM_CONST real *V = c.mf + MJM_F_VERT + 3 * g.vertadr;
    int imax = 0;
    if (g.graphadr < 0 || g.vertnum < MJM_HILLCLIMB_MIN) {
      real best = MJM_R(-3.402823466e38);
      if (g.vertindex >= 0) {
        imax = g.vertindex;
        best = v_dot(ld, ldc3(V + 3 * imax));
      }
      for (int i = 0; i < g.vertnum; i++) {
        real d = v_dot(ld, ldc3(V + 3 * i));
        if (d > best) { best = d; imax = i; }
      }
    } else {
      MJM_CONST int *G = c.mi + MJM_I_GRAPH + g.graphadr;
      int numvert = G[0];
      MJM_CONST int *edgeadr = G + 2;
      MJM_CONST int *globalid = G + 2 + numvert;
      MJM_CONST int *localid = G + 2 + 2 * numvert;
      int cx = (ld.x > MJM_R(0.4) ? 1 : 0) - (ld.x < MJM_R(-0.4) ? 1 : 0) + 1;
      int cy = (ld.y > MJM_R(0.4) ? 1 : 0) - (ld.y < MJM_R(-0.4) ? 1 : 0) + 1;
      int cz = (ld.z > MJM_R(0.4) ? 1 : 0) - (ld.z < MJM_R(-0.4) ? 1 : 0) + 1;
      int seed = c.mi[MJM_I_MESH_EXTREMA + g.extadr + cx * 9 + cy * 3 + cz];
      if (g.meshindex >= 0) {
        real cached = v_dot(ld, ldc3(V + 3 * globalid[g.meshindex]));
        real seeded = v_dot(ld, ldc3(V + 3 * globalid[seed]));
        imax = seeded > cached ? seed : g.meshindex;
      } else {
        imax = seed;
      }
      real best = v_dot(ld, ldc3(V + 3 * globalid[imax]));
      int prev = -1;
      while (imax != prev) {
        prev = imax;
        for (int i = edgeadr[prev]; localid[i] >= 0; i++) {
          int sub = localid[i];
          real d = v_dot(ld, ldc3(V + 3 * globalid[sub]));
          if (d > best) { best = d; imax = sub; }
        }
      }
      g.meshindex = imax;
      imax = globalid[imax];
    }
    g.vertindex = imax;
    res = ldc3(V + 3 * imax);
  }
  return m_mulv(g.rot, res) + g.pos;
}

// support: a point of the difference of the two shapes
static void mjm_mink_support(MjmCtx c, MJM_THR MjmVertex &v, MJM_THR MjmShape &g1, MJM_THR MjmShape &g2, V3 dir, V3 dir_neg) {
  v.vert1 = mjm_support(c, g1, dir);
  v.vert2 = mjm_support(c, g2, dir_neg);
  v.vert = v.vert1 - v.vert2;
  v.index1 = g1.vertindex;
  v.index2 = g2.vertindex;
}

static void mjm_gjk_support(MjmCtx c, MJM_THR MjmVertex &v, MJM_THR MjmShape &g1, MJM_THR MjmShape &g2, V3 x_k, real x_norm) {
  V3 dir_neg = x_k * (1 / x_norm);  // gjkSupport
  mjm_mink_support(c, v, g1, g2, v_neg(dir_neg), dir_neg);
}

// ---------------------------------------------------------------- GJK: do two shapes overlap

// S1D: weights of the point of a segment closest to the origin
static MjmL4 mjm_s1d(V3 s1, V3 s2) {
  V3 diff = s2 - s1;
  real scl = -(v_dot(s2, diff) / v_dot(diff, diff));
  V3 p_o = s2 + diff * scl;  // projectOriginLine
  real mu_max = s1.x - s2.x;
  int index = 0;
  real mu = s1.y - s2.y;
  if (fabs(mu) >= fabs(mu_max)) { mu_max = mu; index = 1; }
  mu = s1.z - s2.z;
  if (fabs(mu) >= fabs(mu_max)) { mu_max = mu; index = 2; }
  real C1 = v_at(p_o, index) - v_at(s2, index);
  real C2 = v_at(s1, index) - v_at(p_o, index);
  MjmL4 l;
  l.v[2] = 0; l.v[3] = 0;
  if (mjm_same_sign(mu_max, C1) && mjm_same_sign(mu_max, C2)) { l.v[0] = C1 / mu_max; l.v[1] = C2 / mu_max; }
  else { l.v[0] = 0; l.v[1] = 1; }
  return l;
}

// projectOriginPlane: the origin projected on the plane of a triangle; returns 1 if the triangle is degenerate
static int mjm_project_origin_plane(V3 v1, V3 v2, V3 v3, MJM_THR V3 &out) {
  V3 d21 = v2 - v1, d31 = v3 - v1, d32 = v3 - v2;
  out = mk3(0, 0, 0);
  V3 n = v_cross(d32, d21);
  real nv = v_dot(n, v2), nn = v_dot(n, n);
  if (nn == 0) return 1;
  if (nv != 0 && nn > MJM_MINVAL) { out = n * (nv / nn); return 0; }
  n = v_cross(d21, d31);
  nv = v_dot(n, v1);
  nn = v_dot(n, n);
  if (nn == 0) return 1;
  if (nv != 0 && nn > MJM_MINVAL) { out = n * (nv / nn); return 0; }
  n = v_cross(d31, d32);
  nv = v_dot(n, v3);
  nn = v_dot(n, n);
  out = n * (nv / nn);
  return 0;
}

// the triangle's signed areas as seen along the axis where it looks largest (shared by S2D and
// triAffineCoord): the weights of point p are c1, c2, c3 divided by m
struct MjmTri { real c1, c2, c3, m; };
static MjmTri mjm_tri_areas(V3 s1, V3 s2, V3 s3, V3 p) {
  real M_14 = s2.y * s3.z - s2.z * s3.y - s1.y * s3.z + s1.z * s3.y + s1.y * s2.z - s1.z * s2.y;
  real M_24 = s2.x * s3.z - s2.z * s3.x - s1.x * s3.z + s1.z * s3.x + s1.x * s2.z - s1.z * s2.x;
  real M_34 = s2.x * s3.y - s2.y * s3.x - s1.x * s3.y + s1.y * s3.x + s1.x * s2.y - s1.y * s2.x;
  real mu1 = fabs(M_14), mu2 = fabs(M_24), mu3 = fabs(M_34);
  int x, y;
  MjmTri t;
  if (mu1 >= mu2 && mu1 >= mu3) { t.m = M_14; x = 1; y = 2; }
  else if (mu2 >= mu3) { t.m = M_24; x = 0; y = 2; }
  else { t.m = M_34; x = 0; y = 1; }
  real ax = v_at(s1, x), ay = v_at(s1, y), bx = v_at(s2, x), by = v_at(s2, y), cx = v_at(s3, x), cy = v_at(s3, y);
  real px = v_at(p, x), py = v_at(p, y);
  t.c1 = px * by + py * cx + bx * cy - px * cy - py * bx - cx * by;
  t.c2 = px * cy + py * ax + cx * ay - px * ay - py * cx - ax * cy;
  t.c3 = px * ay + py * bx + ax * by - px * by - py * ax - bx * ay;
  return t;
}

// S2D: weights of the point of a triangle closest to the origin
static MjmL4 mjm_s2d(V3 s1, V3 s2, V3 s3) {
  V3 p_o;
  if (mjm_project_origin_plane(s1, s2, s3, p_o)) return mjm_s1d(s1, s2);
  MjmTri t = mjm_tri_areas(s1, s2, s3, p_o);
  int comp1 = mjm_same_sign(t.m, t.c1), comp2 = mjm_same_sign(t.m, t.c2), comp3 = mjm_same_sign(t.m, t.c3);
  MjmL4 l;
  l.v[0] = 0; l.v[1] = 0; l.v[2] = 0; l.v[3] = 0;
  if (comp1 && comp2 && comp3) {  // the projection is inside the triangle
    l.v[0] = t.c1 / t.m; l.v[1] = t.c2 / t.m; l.v[2] = t.c3 / t.m;
    return l;
  }
  real dmin = MJM_MAX_LIMIT;  // otherwise the closest of the edges it is outside of
  if (!comp1) {
    MjmL4 sub = mjm_s1d(s2, s3);
    V3 x = s2 * sub.v[0] + s3 * sub.v[1];
    l.v[0] = 0; l.v[1] = sub.v[0]; l.v[2] = sub.v[1];
    dmin = v_dot(x, x);
  }
  if (!comp2) {
    MjmL4 sub = mjm_s1d(s1, s3);
    V3 x = s1 * sub.v[0] + s3 * sub.v[1];
    real d = v_dot(x, x);
    if (d < dmin) { l.v[0] = sub.v[0]; l.v[1] = 0; l.v[2] = sub.v[1]; dmin = d; }
  }
  if (!comp3) {
    MjmL4 sub = mjm_s1d(s1, s2);
    V3 x = s1 * sub.v[0] + s2 * sub.v[1];
    real d = v_dot(x, x);
    if (d < dmin) { l.v[0] = sub.v[0]; l.v[1] = sub.v[1]; l.v[2] = 0; }
  }
  return l;
}

// S3D: weights of the point of a tetrahedron closest to the origin
static MjmL4 mjm_s3d(V3 s1, V3 s2, V3 s3, V3 s4) {
  real C41 = -mjm_det3(s2, s3, s4), C42 = mjm_det3(s1, s3, s4), C43 = -mjm_det3(s1, s2, s4), C44 = mjm_det3(s1, s2, s3);
  real m_det = C41 + C42 + C43 + C44;
  int comp1 = mjm_same_sign(m_det, C41), comp2 = mjm_same_sign(m_det, C42);
  int comp3 = mjm_same_sign(m_det, C43), comp4 = mjm_same_sign(m_det, C44);
  MjmL4 l;
  if (comp1 && comp2 && comp3 && comp4) {  // the origin is inside
    l.v[0] = C41 / m_det; l.v[1] = C42 / m_det; l.v[2] = C43 / m_det; l.v[3] = C44 / m_det;
    return l;
  }
  l.v[0] = 0; l.v[1] = 0; l.v[2] = 0; l.v[3] = 0;
  real dmin = MJM_MAX_LIMIT;
  if (!comp1) {
    MjmL4 sub = mjm_s2d(s2, s3, s4);
    V3 x = s2 * sub.v[0] + s3 * sub.v[1] + s4 * sub.v[2];
    l.v[0] = 0; l.v[1] = sub.v[0]; l.v[2] = sub.v[1]; l.v[3] = sub.v[2];
    dmin = v_dot(x, x);
  }
  if (!comp2) {
    MjmL4 sub = mjm_s2d(s1, s3, s4);
    V3 x = s1 * sub.v[0] + s3 * sub.v[1] + s4 * sub.v[2];
    real d = v_dot(x, x);
    if (d < dmin) { l.v[0] = sub.v[0]; l.v[1] = 0; l.v[2] = sub.v[1]; l.v[3] = sub.v[2]; dmin = d; }
  }
  if (!comp3) {
    MjmL4 sub = mjm_s2d(s1, s2, s4);
    V3 x = s1 * sub.v[0] + s2 * sub.v[1] + s4 * sub.v[2];
    real d = v_dot(x, x);
    if (d < dmin) { l.v[0] = sub.v[0]; l.v[1] = sub.v[1]; l.v[2] = 0; l.v[3] = sub.v[2]; dmin = d; }
  }
  if (!comp4) {
    MjmL4 sub = mjm_s2d(s1, s2, s3);
    V3 x = s1 * sub.v[0] + s2 * sub.v[1] + s3 * sub.v[2];
    real d = v_dot(x, x);
    if (d < dmin) { l.v[0] = sub.v[0]; l.v[1] = sub.v[1]; l.v[2] = sub.v[2]; l.v[3] = 0; }
  }
  return l;
}

// signedDistance: a face's distance from the origin, with its unit normal
static real mjm_signed_distance(MJM_THR V3 &normal, V3 v1, V3 v2, V3 v3) {
  normal = v_cross(v3 - v1, v2 - v1);
  real n2 = v_dot(normal, normal);
  if (n2 > MJM_MINVAL2 && n2 < MJM_MAXVAL2) {
    normal = normal * (1 / sqrt(n2));
    return v_dot(normal, v1);
  }
  return MJM_MAX_LIMIT;  // no normal: the face is ignored
}

// gjkIntersect: once GJK has four points, walk the tetrahedron towards the origin. Returns 1 if the
// shapes overlap (the simplex then surrounds the origin), 0 if they do not, -1 if it cannot tell.
static int mjm_gjk_intersect(MjmCtx c, MJM_THR MjmCcd &st, MJM_THR MjmShape &g1, MJM_THR MjmShape &g2) {
  MjmVertex simplex[4];
  int s[4];
  for (int i = 0; i < 4; i++) { simplex[i] = st.simplex[i]; s[i] = i; }
  int k = st.iterations;
  for (; k < MJM_CCD_ITERATIONS; k++) {
    real dist[4];
    V3 normals[4];
    dist[0] = mjm_signed_distance(normals[0], simplex[s[2]].vert, simplex[s[1]].vert, simplex[s[3]].vert);
    dist[1] = mjm_signed_distance(normals[1], simplex[s[0]].vert, simplex[s[2]].vert, simplex[s[3]].vert);
    dist[2] = mjm_signed_distance(normals[2], simplex[s[1]].vert, simplex[s[0]].vert, simplex[s[3]].vert);
    dist[3] = mjm_signed_distance(normals[3], simplex[s[0]].vert, simplex[s[1]].vert, simplex[s[2]].vert);
    if (dist[3] == 0 || dist[2] == 0 || dist[1] == 0 || dist[0] == 0) {  // the origin is in a face's plane
      st.iterations = k;
      return -1;
    }
    int i = dist[0] < dist[1] ? 0 : 1;
    int j = dist[2] < dist[3] ? 2 : 3;
    int index = dist[i] < dist[j] ? i : j;
    if (dist[index] > 0) {  // the origin is inside
      st.nsimplex = 4;
      for (int q = 0; q < 4; q++) st.simplex[q] = simplex[s[q]];
      st.iterations = k;
      return 1;
    }
    mjm_mink_support(c, simplex[s[index]], g1, g2, normals[index], v_neg(normals[index]));
    if (v_dot(normals[index], simplex[s[index]].vert) < 0) {  // the origin is outside the difference of the shapes
      st.nsimplex = 0;
      st.iterations = k;
      return 0;
    }
    i = (index + 1) & 3;  // keep the orientation
    j = (index + 2) & 3;
    int swap = s[i];
    s[i] = s[j];
    s[j] = swap;
  }
  st.iterations = k;
  return -1;
}

static V3 mjm_lincomb(int n, MjmL4 l, V3 a, V3 b, V3 cc, V3 d) {  // lincomb
  if (n == 1) return a * l.v[0];
  if (n == 2) return a * l.v[0] + b * l.v[1];
  if (n == 3) return a * l.v[0] + b * l.v[1] + cc * l.v[2];
  if (n == 4) return a * l.v[0] + b * l.v[1] + cc * l.v[2] + d * l.v[3];
  return mk3(0, 0, 0);
}

// gjk with no distance wanted: it stops as soon as a plane separates the shapes
static void mjm_gjk(MjmCtx c, MJM_THR MjmCcd &st, MJM_THR MjmShape &g1, MJM_THR MjmShape &g2, int discrete) {
  int backup = 1, n = 0, k = 0;
  MjmL4 lambda;
  lambda.v[0] = 0; lambda.v[1] = 0; lambda.v[2] = 0; lambda.v[3] = 0;
  const real tol = MJM_CCD_TOLERANCE;
  st.separated = 0;
  // two meshes: GJK ends after finitely many steps, so no tolerance is needed
  real epsilon = discrete ? MJM_R(0) : MJM_R(0.5) * (tol * tol);
  real min_norm = discrete ? MJM_MINVAL : tol;
  V3 x_k = st.x1[0] - st.x2[0];
  real x_norm = v_norm(x_k), x_norm_prev = 0;
  for (; k < MJM_CCD_ITERATIONS; k++) {
    if (x_norm < min_norm || fabs(x_norm_prev - x_norm) < MJM_MINVAL) break;  // touching, or no longer moving
    mjm_gjk_support(c, st.simplex[n], g1, g2, x_k, x_norm);
    V3 s_k = st.simplex[n].vert;
    if (v_dot(x_k, x_k - s_k) < epsilon) break;  // no closer point exists (Frank-Wolfe duality gap)
    if (v_dot(x_k, s_k) > 0) {  // a plane separates the shapes
      st.separated = 1;
      st.iterations = k;
      st.nsimplex = 0;
      st.nx = 0;
      st.dist[0] = MJM_MAX_LIMIT;
      return;
    }
    if (n == 3 && backup) {  // a tetrahedron: the sturdier yes/no test decides
      st.iterations = k;
      int ret = mjm_gjk_intersect(c, st, g1, g2);
      if (ret != -1) {
        st.nx = 0;
        st.separated = ret == 0;
        st.dist[0] = ret > 0 ? MJM_R(0) : MJM_MAX_LIMIT;
        return;
      }
      k = st.iterations;
      backup = 0;
    }
    // subdistance: the point of the simplex closest to the origin, then drop the corners it does not use
    if (n == 3) lambda = mjm_s3d(st.simplex[0].vert, st.simplex[1].vert, st.simplex[2].vert, st.simplex[3].vert);
    else if (n == 2) lambda = mjm_s2d(st.simplex[0].vert, st.simplex[1].vert, st.simplex[2].vert);
    else if (n == 1) lambda = mjm_s1d(st.simplex[0].vert, st.simplex[1].vert);
    else { lambda.v[0] = 1; lambda.v[1] = 0; lambda.v[2] = 0; lambda.v[3] = 0; }
    n = 0;
    for (int i = 0; i < 4; i++) {
      if (lambda.v[i] == 0) continue;
      st.simplex[n] = st.simplex[i];
      lambda.v[n++] = lambda.v[i];
    }
    if (n < 1) {
      st.iterations = k;
      st.nsimplex = 0;
      st.nx = 0;
      st.dist[0] = MJM_MAX_LIMIT;
      st.separated = 1;
      return;
    }
    x_k = mjm_lincomb(n, lambda, st.simplex[0].vert, st.simplex[1].vert, st.simplex[2].vert, st.simplex[3].vert);
    x_norm_prev = x_norm;
    x_norm = v_norm(x_k);
    if (n == 4) break;  // a tetrahedron around the origin
  }
  if (n > 0) {
    st.x1[0] = mjm_lincomb(n, lambda, st.simplex[0].vert1, st.simplex[1].vert1, st.simplex[2].vert1, st.simplex[3].vert1);
    st.x2[0] = mjm_lincomb(n, lambda, st.simplex[0].vert2, st.simplex[1].vert2, st.simplex[2].vert2, st.simplex[3].vert2);
  }
  // a last look for a separating plane. (At a norm of exactly zero the C code searches along a direction
  // that is not a number, which finds nothing and leaves the search caches where they are.)
  if (x_norm > 0) {
    MjmVertex tmp;
    mjm_gjk_support(c, tmp, g1, g2, x_k, x_norm);
    if (v_dot(x_k, tmp.vert) > 0) st.separated = 1;
  }
  if (n == 4 && !st.separated) x_norm = 0;
  st.nx = 1;
  st.iterations = k;
  st.nsimplex = n;
  st.dist[0] = x_norm;
}

// ---------------------------------------------------------------- EPA: how deep two overlapping shapes are

// the polytope in the working memory. Vertex i: vert, vert1, vert2 and its two mesh vertices.
// Face f: its three vertices (10 bits each), the faces across its three edges, and its place in the
// candidate list (-1: not a candidate, -2: deleted); the origin's projection on it and that squared.
static inline V3 mjm_pvert(MjmCtx c, int i) { return ld3(c.ws + MJM_W_EPA_VERT + 9 * i); }
static inline V3 mjm_pvert1(MjmCtx c, int i) { return ld3(c.ws + MJM_W_EPA_VERT + 9 * i + 3); }
static inline V3 mjm_pvert2(MjmCtx c, int i) { return ld3(c.ws + MJM_W_EPA_VERT + 9 * i + 6); }
static inline int mjm_fvert(int verts, int k) { return (verts >> (10 * k)) & 0x3FF; }

static int mjm_insert_vertex(MjmCtx c, MJM_THR MjmPoly &pt, MJM_THR MjmVertex &v) {  // insertVertex
  int n = pt.nverts++;
  MJM_DEV real *o = c.ws + MJM_W_EPA_VERT + 9 * n;
  st3(o, v.vert);
  st3(o + 3, v.vert1);
  st3(o + 6, v.vert2);
  c.wi[MJM_WI_EPA_VIDX + 2 * n] = v.index1;
  c.wi[MJM_WI_EPA_VIDX + 2 * n + 1] = v.index2;
  return n;
}

static void mjm_load_vertex(MjmCtx c, int i, MJM_THR MjmVertex &v) {
  v.vert = mjm_pvert(c, i);
  v.vert1 = mjm_pvert1(c, i);
  v.vert2 = mjm_pvert2(c, i);
  v.index1 = c.wi[MJM_WI_EPA_VIDX + 2 * i];
  v.index2 = c.wi[MJM_WI_EPA_VIDX + 2 * i + 1];
}

// epaSupport: a new polytope vertex in direction d
static int mjm_epa_support(MjmCtx c, MJM_THR MjmPoly &pt, MJM_THR MjmShape &g1, MJM_THR MjmShape &g2, V3 d, real dnorm) {
  V3 dir = mk3(1, 0, 0);
  if (dnorm > MJM_MINVAL) dir = mk3(d.x / dnorm, d.y / dnorm, d.z / dnorm);
  MjmVertex v;
  mjm_mink_support(c, v, g1, g2, dir, v_neg(dir));
  return mjm_insert_vertex(c, pt, v);
}

// attachFace: a new face; returns its squared distance from the origin (0: degenerate)
static real mjm_attach_face(MjmCtx c, MJM_THR MjmPoly &pt, int v1, int v2, int v3, int adj1, int adj2, int adj3) {
  int f = pt.nfaces++;
  MJM_DEV int *fi = c.wi + MJM_WI_EPA_FACE + 5 * f;
  fi[0] = v1 + (v2 << 10) + (v3 << 20);
  fi[1] = adj1;
  fi[2] = adj2;
  fi[3] = adj3;
  fi[4] = -1;
  c.ws[MJM_W_EPA_NORM2 + f] = 0;
  V3 r;
  if (mjm_project_origin_plane(mjm_pvert(c, v3), mjm_pvert(c, v2), mjm_pvert(c, v1), r)) return 0;
  if (v_dot(r, mjm_pvert(c, v1) - pt.center) < 0) r = v_neg(r);  // pointing out of the polytope
  st3(c.ws + MJM_W_EPA_PR + 3 * f, r);
  real d2 = v_dot(r, r);
  c.ws[MJM_W_EPA_NORM2 + f] = d2;
  return d2;
}

// replaceSimplex3: the simplex becomes the triangle of three polytope vertices, and the polytope is emptied
static void mjm_replace_simplex3(MjmCtx c, MJM_THR MjmPoly &pt, MJM_THR MjmCcd &st, int v1, int v2, int v3) {
  st.nsimplex = 3;
  mjm_load_vertex(c, v1, st.simplex[0]);
  mjm_load_vertex(c, v2, st.simplex[1]);
  mjm_load_vertex(c, v3, st.simplex[2]);
  pt.nfaces = 0;
  pt.nverts = 0;
  pt.nmap = 0;
}

static void mjm_fill_map(MjmCtx c, MJM_THR MjmPoly &pt, int n) {  // the first faces are all candidates
  for (int i = 0; i < n; i++) {
    c.wi[MJM_WI_EPA_MAP + i] = i;
    c.wi[MJM_WI_EPA_FACE + 5 * i + 4] = i;
  }
  pt.nmap = n;
}

static M3 mjm_rotmat(V3 axis) {  // rotmat: a turn of 120 degrees about an axis
  real n = v_norm(axis);
  real u1 = axis.x / n, u2 = axis.y / n, u3 = axis.z / n;
  const real sn = MJM_R(0.86602540378), cs = MJM_R(-0.5);
  M3 R;
  R.m[0] = cs + u1 * u1 * (1 - cs); R.m[1] = u1 * u2 * (1 - cs) - u3 * sn; R.m[2] = u1 * u3 * (1 - cs) + u2 * sn;
  R.m[3] = u2 * u1 * (1 - cs) + u3 * sn; R.m[4] = cs + u2 * u2 * (1 - cs); R.m[5] = u2 * u3 * (1 - cs) - u1 * sn;
  R.m[6] = u1 * u3 * (1 - cs) - u2 * sn; R.m[7] = u2 * u3 * (1 - cs) + u1 * sn; R.m[8] = cs + u3 * u3 * (1 - cs);
  return R;
}

static int mjm_ray_triangle(V3 v1, V3 v2, V3 v3, V3 v4, V3 v5) {  // rayTriangle
  V3 d12 = v2 - v1, d13 = v3 - v1, d14 = v4 - v1, d15 = v5 - v1;
  real vol1 = mjm_det3(d13, d14, d12), vol2 = mjm_det3(d14, d15, d12), vol3 = mjm_det3(d15, d13, d12);
  if (vol1 >= 0 && vol2 >= 0 && vol3 >= 0) return 1;
  if (vol1 <= 0 && vol2 <= 0 && vol3 <= 0) return -1;
  return 0;
}

static int mjm_same_side(V3 p0, V3 p1, V3 p2, V3 p3) {  // sameSide
  V3 n = v_cross(p1 - p0, p2 - p0);
  real d1 = v_dot(n, p3 - p0), d2 = v_dot(n, v_neg(p0));
  return (d1 > 0 && d2 > 0) || (d1 < 0 && d2 < 0);
}
static int mjm_test_tetra(V3 p0, V3 p1, V3 p2, V3 p3) {  // testTetra: is the origin inside
  return mjm_same_side(p0, p1, p2, p3) && mjm_same_side(p1, p2, p3, p0) && mjm_same_side(p2, p3, p0, p1) &&
         mjm_same_side(p3, p0, p1, p2);
}

static int mjm_tri_point_intersect(V3 v1, V3 v2, V3 v3, V3 p) {  // triPointIntersect
  MjmTri t = mjm_tri_areas(v1, v2, v3, p);
  real l1 = t.c1 / t.m, l2 = t.c2 / t.m, l3 = t.c3 / t.m;
  if (l1 < 0 || l2 < 0 || l3 < 0) return 0;
  V3 pr = v1 * l1 + v2 * l2 + v3 * l3;
  return v_norm(pr - p) < MJM_MINVAL;
}

// polytope3: GJK ended on a triangle: one more point on each side of it. Returns 0 when the polytope
// stands. (The C test that the hexahedron holds the origin only runs at a nonzero distance, and the
// distance has been set to zero before this point, so it is left out.)
static int mjm_polytope3(MjmCtx c, MJM_THR MjmPoly &pt, MJM_THR MjmCcd &st, MJM_THR MjmShape &g1, MJM_THR MjmShape &g2) {
  V3 v1 = st.simplex[0].vert, v2 = st.simplex[1].vert, v3 = st.simplex[2].vert;
  pt.center = (v1 + v2 + v3) * MJM_R(1.0 / 3.0);
  V3 n = v_cross(v2 - v1, v3 - v1);
  real n_norm = v_norm(n);
  if (n_norm < MJM_MINVAL) return 4;  // mjEPA_P3_BAD_NORMAL
  int v1i = mjm_insert_vertex(c, pt, st.simplex[0]);
  int v2i = mjm_insert_vertex(c, pt, st.simplex[1]);
  int v3i = mjm_insert_vertex(c, pt, st.simplex[2]);
  int v5i = mjm_epa_support(c, pt, g1, g2, v_neg(n), n_norm);
  int v4i = mjm_epa_support(c, pt, g1, g2, n, n_norm);
  if (mjm_tri_point_intersect(v1, v2, v3, mjm_pvert(c, v4i))) return 5;  // mjEPA_P3_INVALID_V4
  if (mjm_tri_point_intersect(v1, v2, v3, mjm_pvert(c, v5i))) return 6;  // mjEPA_P3_INVALID_V5
  if (mjm_attach_face(c, pt, v4i, v1i, v2i, 1, 3, 2) < MJM_MINDIST3) return 8;  // mjEPA_P3_ORIGIN_ON_FACE
  if (mjm_attach_face(c, pt, v4i, v3i, v1i, 2, 4, 0) < MJM_MINDIST3) return 8;
  if (mjm_attach_face(c, pt, v4i, v2i, v3i, 0, 5, 1) < MJM_MINDIST3) return 8;
  if (mjm_attach_face(c, pt, v5i, v2i, v1i, 5, 0, 4) < MJM_MINDIST3) return 8;
  if (mjm_attach_face(c, pt, v5i, v1i, v3i, 3, 1, 5) < MJM_MINDIST3) return 8;
  if (mjm_attach_face(c, pt, v5i, v3i, v2i, 4, 2, 3) < MJM_MINDIST3) return 8;
  mjm_fill_map(c, pt, 6);
  return 0;
}

// polytope2: GJK ended on a segment: three more points around it make a hexahedron
static int mjm_polytope2(MjmCtx c, MJM_THR MjmPoly &pt, MJM_THR MjmCcd &st, MJM_THR MjmShape &g1, MJM_THR MjmShape &g2) {
  V3 v1 = st.simplex[0].vert, v2 = st.simplex[1].vert;
  pt.center = (v1 + v2) * MJM_R(0.5);
  V3 diff = v2 - v1;
  real value = MJM_MAX_LIMIT;
  int index = 0;
  for (int i = 0; i < 3; i++)
    if (fabs(v_at(diff, i)) < value) { value = fabs(v_at(diff, i)); index = i; }
  V3 e = mk3(index == 0 ? MJM_R(1) : MJM_R(0), index == 1 ? MJM_R(1) : MJM_R(0), index == 2 ? MJM_R(1) : MJM_R(0));
  V3 d1 = v_cross(e, diff);
  M3 R = mjm_rotmat(diff);
  V3 d2 = m_mulv(R, d1);
  V3 d3 = m_mulv(R, d2);
  int v1i = mjm_insert_vertex(c, pt, st.simplex[0]);
  int v2i = mjm_insert_vertex(c, pt, st.simplex[1]);
  int v3i = mjm_epa_support(c, pt, g1, g2, d1, v_norm(d1));
  int v4i = mjm_epa_support(c, pt, g1, g2, d2, v_norm(d2));
  int v5i = mjm_epa_support(c, pt, g1, g2, d3, v_norm(d3));
  V3 v3 = mjm_pvert(c, v3i), v4 = mjm_pvert(c, v4i), v5 = mjm_pvert(c, v5i);
  // a face through the origin: go on from that triangle instead
  if (mjm_attach_face(c, pt, v1i, v3i, v4i, 1, 3, 2) < MJM_MINDIST2) { mjm_replace_simplex3(c, pt, st, v1i, v3i, v4i); return mjm_polytope3(c, pt, st, g1, g2); }
  if (mjm_attach_face(c, pt, v1i, v5i, v3i, 2, 4, 0) < MJM_MINDIST2) { mjm_replace_simplex3(c, pt, st, v1i, v5i, v3i); return mjm_polytope3(c, pt, st, g1, g2); }
  if (mjm_attach_face(c, pt, v1i, v4i, v5i, 0, 5, 1) < MJM_MINDIST2) { mjm_replace_simplex3(c, pt, st, v1i, v4i, v5i); return mjm_polytope3(c, pt, st, g1, g2); }
  if (mjm_attach_face(c, pt, v2i, v4i, v3i, 5, 0, 4) < MJM_MINDIST2) { mjm_replace_simplex3(c, pt, st, v2i, v4i, v3i); return mjm_polytope3(c, pt, st, g1, g2); }
  if (mjm_attach_face(c, pt, v2i, v3i, v5i, 3, 1, 5) < MJM_MINDIST2) { mjm_replace_simplex3(c, pt, st, v2i, v3i, v5i); return mjm_polytope3(c, pt, st, g1, g2); }
  if (mjm_attach_face(c, pt, v2i, v5i, v4i, 4, 2, 3) < MJM_MINDIST2) { mjm_replace_simplex3(c, pt, st, v2i, v5i, v4i); return mjm_polytope3(c, pt, st, g1, g2); }
  if (!mjm_ray_triangle(v1, v2, v3, v4, v5)) return 2;  // mjEPA_P2_NONCONVEX
  mjm_fill_map(c, pt, 6);
  return 0;
}

// polytope4: GJK ended on a tetrahedron around the origin
static int mjm_polytope4(MjmCtx c, MJM_THR MjmPoly &pt, MJM_THR MjmCcd &st, MJM_THR MjmShape &g1, MJM_THR MjmShape &g2) {
  int v1 = mjm_insert_vertex(c, pt, st.simplex[0]);
  int v2 = mjm_insert_vertex(c, pt, st.simplex[1]);
  int v3 = mjm_insert_vertex(c, pt, st.simplex[2]);
  int v4 = mjm_insert_vertex(c, pt, st.simplex[3]);
  pt.center = (st.simplex[0].vert + st.simplex[1].vert + st.simplex[2].vert + st.simplex[3].vert) * MJM_R(0.25);
  if (mjm_attach_face(c, pt, v1, v2, v3, 1, 3, 2) < MJM_MINDIST4) { mjm_replace_simplex3(c, pt, st, v1, v2, v3); return mjm_polytope3(c, pt, st, g1, g2); }
  if (mjm_attach_face(c, pt, v1, v4, v2, 2, 3, 0) < MJM_MINDIST4) { mjm_replace_simplex3(c, pt, st, v1, v4, v2); return mjm_polytope3(c, pt, st, g1, g2); }
  if (mjm_attach_face(c, pt, v1, v3, v4, 0, 3, 1) < MJM_MINDIST4) { mjm_replace_simplex3(c, pt, st, v1, v3, v4); return mjm_polytope3(c, pt, st, g1, g2); }
  if (mjm_attach_face(c, pt, v4, v3, v2, 2, 0, 1) < MJM_MINDIST4) { mjm_replace_simplex3(c, pt, st, v4, v3, v2); return mjm_polytope3(c, pt, st, g1, g2); }
  if (!mjm_test_tetra(mjm_pvert(c, v1), mjm_pvert(c, v2), mjm_pvert(c, v3), mjm_pvert(c, v4))) return 9;  // mjEPA_P4_MISSING_ORIGIN
  mjm_fill_map(c, pt, 4);
  return 0;
}

// horizonRec's test: does the new point w lie above face f, so that the face must go?
static inline int mjm_sees(MjmCtx c, int f, V3 w) {
  real d = v_dot(ld3(c.ws + MJM_W_EPA_PR + 3 * f), w) - c.ws[MJM_W_EPA_NORM2 + f];  // height times the face's distance
#ifdef MJM_DOUBLE
  return d > MJM_MINVAL;
#else
  return d > 0 && d * d > MJM_SEES_HEIGHT2 * c.ws[MJM_W_EPA_NORM2 + f];
#endif
}

static void mjm_delete_face(MjmCtx c, MJM_THR MjmPoly &pt, int f) {  // deleteFace
  MJM_DEV int *face = c.wi + MJM_WI_EPA_FACE;
  int idx = face[5 * f + 4];
  if (idx >= 0) {
    int last = c.wi[MJM_WI_EPA_MAP + --pt.nmap];
    c.wi[MJM_WI_EPA_MAP + idx] = last;
    face[5 * last + 4] = idx;
  }
  face[5 * f + 4] = -2;
}

static inline int mjm_get_edge(int verts, int start) {  // getEdge: which edge of a face starts at a vertex
  if (mjm_fvert(verts, 0) == start) return 0;
  if (mjm_fvert(verts, 1) == start) return 1;
  return 2;
}

// horizon, horizonRec: delete every face the new point w can see, starting at a face and walking across
// edges; the edges where the walk meets a face that w cannot see are the horizon. The C code recurses;
// here the same walk, in the same order, keeps its own stack (a face is on it at most once).
static void mjm_horizon(MjmCtx c, MJM_THR MjmPoly &pt, int start) {
  MJM_DEV int *face = c.wi + MJM_WI_EPA_FACE;
  MJM_DEV int *stack = c.wi + MJM_WI_EPA_STACK;
  MJM_DEV int *hzn = c.wi + MJM_WI_EPA_HORIZON;
  mjm_delete_face(c, pt, start);
  int sp = 1;
  stack[0] = start | (2 << 16);  // face, the edge it was entered by (the start face: all three edges), edges done
  while (sp > 0) {
    int frame = stack[sp - 1];
    int f = frame & 0xFFFF, e = (frame >> 16) & 3, k = (frame >> 20) & 3;
    if (k == (sp == 1 ? 3 : 2)) { sp--; continue; }
    k++;
    stack[sp - 1] = f | (e << 16) | (k << 20);
    int i = (e + k) % 3;
    int adj = face[5 * f + 1 + i];
    if (face[5 * adj + 4] <= -2) continue;  // already deleted
    int adj_edge = mjm_get_edge(face[5 * adj], mjm_fvert(face[5 * f], (i + 1) % 3));
    if (mjm_sees(c, adj, pt.w)) {
      mjm_delete_face(c, pt, adj);  // w sees it: walk on across its other two edges
      if (sp < MJM_EPA_MAXFACE) stack[sp++] = adj | (adj_edge << 16);
    } else if (pt.nedges < MJM_EPA_MAXHORIZON) {
      hzn[2 * pt.nedges] = adj;  // addEdge
      hzn[2 * pt.nedges + 1] = adj_edge;
      pt.nedges++;
    } else {
      c.wi[MJM_WI_FLAGS] |= MJM_FLAG_CCD_OVERFLOW;
    }
  }
}

// epa: grow the polytope towards the surface of the difference of the two shapes until its closest
// face is on that surface. Returns that face (-1: none); depth and witness points go to st.
static int mjm_epa(MjmCtx c, MJM_THR MjmCcd &st, MJM_THR MjmPoly &pt, MJM_THR MjmShape &g1, MJM_THR MjmShape &g2, int discrete) {
  MJM_DEV int *faces = c.wi + MJM_WI_EPA_FACE;
  MJM_DEV int *map = c.wi + MJM_WI_EPA_MAP;
  MJM_DEV int *vidx = c.wi + MJM_WI_EPA_VIDX;
  MJM_DEV int *hzn = c.wi + MJM_WI_EPA_HORIZON;
  MJM_DEV real *pr = c.ws + MJM_W_EPA_PR;
  MJM_DEV real *norm2 = c.ws + MJM_W_EPA_NORM2;
  real upper = MJM_MAX_LIMIT, upper2 = MJM_MAX_LIMIT, lower2;
  int face = -1, pface = -1;
  real tolerance = discrete ? MJM_MINEPATOL : MJM_CCD_TOLERANCE;
  int kmax = MJM_CCD_ITERATIONS < 1000 ? MJM_CCD_ITERATIONS : 1000;
  for (int k = 0; k < kmax; k++) {
    pface = face;
    lower2 = MJM_MAX_LIMIT;
    for (int i = 0; i < pt.nmap; i++) {  // the candidate closest to the origin: a lower bound on the depth
      int f = map[i];
      if (norm2[f] < lower2) { face = f; lower2 = norm2[f]; }
    }
    if (lower2 > upper2 || face < 0) { face = pface; break; }
    if (lower2 <= 0) break;  // the origin lies in the face's plane
    real lower = sqrt(lower2);
    V3 fv = ld3(pr + 3 * face);
    int wi = mjm_epa_support(c, pt, g1, g2, fv, lower);
    V3 w = mjm_pvert(c, wi);
    real upper_k = v_dot(fv, w) / lower;  // an upper bound
    if (upper_k < upper) { upper = upper_k; upper2 = upper * upper; }
    if (upper - lower < tolerance) {
      if (k == 0 && upper < lower - MJM_EPA_SLACK) face = -1;  // no contact
      break;
    }
    if (discrete) {  // two meshes: a support point seen before means the face is on the surface
      int i = 0, nverts = pt.nverts - 1;
      for (; i < nverts; i++)
        if (vidx[2 * wi] == vidx[2 * i] && vidx[2 * wi + 1] == vidx[2 * i + 1]) break;
      if (i != nverts) break;
    }
    pt.w = w;
    mjm_horizon(c, pt, face);
    if (pt.nedges < 3) { face = -1; break; }
    int nfaces = pt.nfaces, nedges = pt.nedges;
    if (nedges > MJM_EPA_MAXFACE - pt.nfaces) break;  // no room for the new faces
    // new faces from w to the horizon, each knowing its neighbours
    int hi = hzn[0], he = hzn[1];
    int hv = faces[5 * hi];
    int v1 = mjm_fvert(hv, he), v2 = mjm_fvert(hv, (he + 1) % 3);
    faces[5 * hi + 1 + he] = nfaces;
    real dist2 = mjm_attach_face(c, pt, wi, v2, v1, nfaces + nedges - 1, hi, nfaces + 1);
    if (dist2 == 0) { face = -1; break; }
    if (dist2 >= lower2 && dist2 <= upper2) {
      int i = pt.nmap++;
      map[i] = pt.nfaces - 1;
      faces[5 * (pt.nfaces - 1) + 4] = i;
    }
    for (int i = 1; i < nedges; i++) {
      int cur = nfaces + i, next = nfaces + (i + 1) % nedges;
      hi = hzn[2 * i];
      he = hzn[2 * i + 1];
      hv = faces[5 * hi];
      v1 = mjm_fvert(hv, he);
      v2 = mjm_fvert(hv, (he + 1) % 3);
      faces[5 * hi + 1 + he] = cur;
      dist2 = mjm_attach_face(c, pt, wi, v2, v1, cur - 1, hi, next);
      if (dist2 == 0) { face = -1; break; }
      if (dist2 >= lower2 && dist2 <= upper2) {
        int idx = pt.nmap++;
        map[idx] = pt.nfaces - 1;
        faces[5 * (pt.nfaces - 1) + 4] = idx;
      }
    }
    pt.nedges = 0;
    if (!pt.nmap || face < 0) break;
  }
  if (face < 0) {
    st.nx = 0;
    st.dist[0] = 0;
    return -1;
  }
  // epaWitness: the face's closest point to the origin, taken back to each shape
  int fverts = faces[5 * face];
  int a = mjm_fvert(fverts, 0), b = mjm_fvert(fverts, 1), cc = mjm_fvert(fverts, 2);
  MjmTri t = mjm_tri_areas(mjm_pvert(c, a), mjm_pvert(c, b), mjm_pvert(c, cc), ld3(pr + 3 * face));
  real l1 = t.c1 / t.m, l2 = t.c2 / t.m, l3 = t.c3 / t.m;
  st.x1[0] = mjm_pvert1(c, a) * l1 + mjm_pvert1(c, b) * l2 + mjm_pvert1(c, cc) * l3;
  st.x2[0] = mjm_pvert2(c, a) * l1 + mjm_pvert2(c, b) * l2 + mjm_pvert2(c, cc) * l3;
  st.dist[0] = -sqrt(norm2[face]);
  st.nx = 1;
  return face;
}

// ---------------------------------------------------------------- several points between two meshes

// simplexDim: is the EPA face's side on one mesh a vertex (1), an edge (2) or a face (3)
static int mjm_simplex_dim(MJM_THR int *vi, MJM_THR V3 *v) {
  if (vi[0] == vi[1]) {
    if (vi[0] == vi[2]) return 1;
    vi[1] = vi[2];
    v[1] = v[2];
    return 2;
  }
  return (vi[2] == vi[0] || vi[2] == vi[1]) ? 2 : 3;
}

// intersect: up to two numbers that two lists share
static int mjm_common(MJM_CONST int *a, int na, MJM_CONST int *b, int nb, MJM_THR int *out) {
  int count = 0;
  for (int i = 0; i < na; i++)
    for (int j = 0; j < nb; j++)
      if (a[i] == b[j]) {
        out[count++] = a[i];
        if (count == 2) return 2;
      }
  return count;
}
static int mjm_common2(MJM_THR int *a, int na, MJM_CONST int *b, int nb, MJM_THR int *out) {
  int count = 0;
  for (int i = 0; i < na; i++)
    for (int j = 0; j < nb; j++)
      if (a[i] == b[j]) {
        out[count++] = a[i];
        if (count == 2) return 2;
      }
  return count;
}

// meshNormals: the normals (world) of the mesh faces that contain the feature, and which faces they are
static int mjm_mesh_normals(MjmCtx c, int dim, MJM_THR int *vi, MjmShape g, MJM_DEV real *nout, MJM_DEV int *iout) {
  MJM_CONST int *mapadr = c.mi + MJM_I_POLYMAPADR + g.vertadr;
  MJM_CONST int *mapnum = c.mi + MJM_I_POLYMAPNUM + g.vertadr;
  MJM_CONST int *map = c.mi + MJM_I_POLYMAP;
  MJM_CONST real *pn = c.mf + MJM_F_POLYNORMAL + 3 * g.polyadr;
  int v1 = vi[0], v2 = vi[1], v3 = vi[2];
  int e[2], f[2];
  e[0] = 0; e[1] = 0; f[0] = 0; f[1] = 0;
  if (dim == 3) {  // three vertices: one face
    int n = mjm_common(map + mapadr[v1], mapnum[v1], map + mapadr[v2], mapnum[v2], e);
    if (n == 0) return 0;
    n = mjm_common2(e, n, map + mapadr[v3], mapnum[v3], f);
    if (n == 0) return 0;
    st3(nout, m_mulv(g.rot, ldc3(pn + 3 * f[0])));
    iout[0] = f[0];
    return 1;
  }
  if (dim == 2) {  // an edge: its two faces
    int n = mjm_common(map + mapadr[v1], mapnum[v1], map + mapadr[v2], mapnum[v2], e);
    for (int i = 0; i < n; i++) {
      st3(nout + 3 * i, m_mulv(g.rot, ldc3(pn + 3 * e[i])));
      iout[i] = e[i];
    }
    return n;
  }
  if (dim == 1) {  // a vertex: all faces around it
    int num = mapnum[v1];
    for (int i = 0; i < num; i++) {
      int idx = map[mapadr[v1] + i];
      st3(nout + 3 * i, m_mulv(g.rot, ldc3(pn + 3 * idx)));
      iout[i] = idx;
    }
    return num;
  }
  return 0;
}

// meshEdgeNormals: directions of the edges that leave the feature's first vertex, and where they end
static int mjm_mesh_edge_normals(MjmCtx c, int dim, MjmShape g, V3 v1, V3 v2, int v1i, MJM_DEV real *nout, MJM_DEV real *endout) {
  if (dim == 2) {
    st3(endout, v2);
    st3(nout, mjm_normalize(v2 - v1));
    return 1;
  }
  if (dim == 1) {
    int adr = c.mi[MJM_I_POLYMAPADR + g.vertadr + v1i], num = c.mi[MJM_I_POLYMAPNUM + g.vertadr + v1i];
    for (int i = 0; i < num; i++) {
      int idx = c.mi[MJM_I_POLYMAP + adr + i];
      int padr = c.mi[MJM_I_POLYVERTADR + g.polyadr + idx], nvert = c.mi[MJM_I_POLYVERTNUM + g.polyadr + idx];
      for (int j = 0; j < nvert; j++)
        if (c.mi[MJM_I_POLYVERT + padr + j] == v1i) {  // the vertex before it in this face
          int k = j == 0 ? nvert - 1 : j - 1;
          V3 e = m_mulv(g.rot, ldc3(c.mf + MJM_F_VERT + 3 * (g.vertadr + c.mi[MJM_I_POLYVERT + padr + k]))) + g.pos;
          st3(endout + 3 * i, e);
          st3(nout + 3 * i, mjm_normalize(e - v1));
          break;
        }
    }
    return num;
  }
  return 0;
}

static int mjm_mesh_face(MjmCtx c, MjmShape g, int idx, MJM_DEV real *out) {  // meshFace: a face's corners (world)
  int adr = c.mi[MJM_I_POLYVERTADR + g.polyadr + idx], nvert = c.mi[MJM_I_POLYVERTNUM + g.polyadr + idx];
  for (int i = nvert - 1, j = 0; i >= 0; i--, j++)
    st3(out + 3 * j, m_mulv(g.rot, ldc3(c.mf + MJM_F_VERT + 3 * (g.vertadr + c.mi[MJM_I_POLYVERT + adr + i]))) + g.pos);
  return nvert;
}

static real mjm_area4(V3 a, V3 b, V3 cc, V3 d) {  // area4
  return MJM_R(0.5) * v_norm(v_cross(d - a, b - d) + v_cross(cc - b, a - cc));
}

// polygonQuad: four corners of a convex polygon that span the largest area
static void mjm_polygon_quad(MJM_DEV real *poly, int np, MJM_THR int *res) {
  int b = 1, cc = 2, d = 3;
  res[0] = 0; res[1] = b; res[2] = cc; res[3] = d;
  real m = mjm_area4(ld3(poly), ld3(poly + 3 * b), ld3(poly + 3 * cc), ld3(poly + 3 * d));
  int guard = 64 * np;  // every step below raises the area, so this never ends the search; it only bounds a NaN
  for (int a = 0; a < np; a++) {
    while (guard-- > 0) {
      real m_next = mjm_area4(ld3(poly + 3 * a), ld3(poly + 3 * b), ld3(poly + 3 * cc), ld3(poly + 3 * ((d + 1) % np)));
      if (m_next <= m) break;
      m = m_next;
      d = (d + 1) % np;
      res[0] = a; res[1] = b; res[2] = cc; res[3] = d;
      while (guard-- > 0) {
        m_next = mjm_area4(ld3(poly + 3 * a), ld3(poly + 3 * b), ld3(poly + 3 * ((cc + 1) % np)), ld3(poly + 3 * d));
        if (m_next <= m) break;
        m = m_next;
        cc = (cc + 1) % np;
        res[0] = a; res[1] = b; res[2] = cc; res[3] = d;
      }
      while (guard-- > 0) {
        m_next = mjm_area4(ld3(poly + 3 * a), ld3(poly + 3 * ((b + 1) % np)), ld3(poly + 3 * cc), ld3(poly + 3 * d));
        if (m_next <= m) break;
        m = m_next;
        b = (b + 1) % np;
        res[0] = a; res[1] = b; res[2] = cc; res[3] = d;
      }
    }
    if (b == a) {
      b = (b + 1) % np;
      if (cc == b) {
        cc = (cc + 1) % np;
        if (d == cc) d = (d + 1) % np;
      }
    }
  }
}

// witnessOnFace: a clipped corner v is the point on shape 2; the point on shape 1 lies along dir at the
// corner's distance from the clipping face (through p with normal n). That signed distance is the depth.
static void mjm_witness_on_face(MJM_THR MjmCcd &st, int i, V3 v, V3 p, V3 n, V3 dir) {
  real dist = v_dot(v - p, n);
  st.x1[i] = v + dir * (-fabs(dist));
  st.x2[i] = v;
  st.dist[i] = dist;
}

// polygonClip: face 2 cut down to the part in front of face 1 (the prism over face 1 along n)
static void mjm_polygon_clip(MjmCtx c, MJM_THR MjmCcd &st, MJM_DEV real *face1, int nface1, MJM_DEV real *face2, int nface2, V3 n, V3 dir) {
  if (nface1 < 3) return;  // the clipping face must be at least a triangle
  MJM_DEV real *pn = c.ws + MJM_W_MC_PN;
  MJM_DEV real *pd = c.ws + MJM_W_MC_PD;
  for (int i = 0; i < nface1; i++) {  // planeNormal: the plane through each edge of face 1, along n
    V3 a = ld3(face1 + 3 * i), b = ld3(face1 + 3 * (i + 1 < nface1 ? i + 1 : 0));
    V3 res = mjm_normalize(v_cross(b - a, (a + n) - a));
    st3(pn + 3 * i, res);
    pd[i] = v_dot(res, a);
  }
  MJM_DEV real *poly = c.ws + MJM_W_MC_POLY;
  MJM_DEV real *clip = c.ws + MJM_W_MC_CLIP;
  const int cap = 2 * MJM_NPOLYMAX;
  int npoly = nface2, nclip = 0;
  for (int i = 0; i < 3 * nface2; i++) poly[i] = face2[i];
  for (int e = 0; e < nface1; e++) {
    V3 fe = ld3(face1 + 3 * e), pne = ld3(pn + 3 * e);
    for (int i = 0; i < npoly; i++) {
      V3 P = ld3(poly + 3 * i), Q = ld3(poly + 3 * (i < npoly - 1 ? i + 1 : 0));
      V3 PQ = Q - P;
      int in1 = v_dot(P - fe, pne) > -MJM_MINVAL, in2 = v_dot(Q - fe, pne) > -MJM_MINVAL;  // halfspace
      if (!in1 && !in2) continue;
      if (nclip + 2 > cap) { c.wi[MJM_WI_FLAGS] |= MJM_FLAG_CCD_OVERFLOW; break; }
      if (in1 && in2) {
        st3(clip + 3 * nclip++, Q);
        continue;
      }
      real tmp = v_dot(pne, PQ);  // where the edge P-Q crosses the plane
      if (tmp != 0) {
        real t = (pd[e] - v_dot(pne, P)) / tmp;
        if (t >= 0 && t <= 1) st3(clip + 3 * nclip++, P + PQ * t);
      }
      if (in2) st3(clip + 3 * nclip++, Q);
    }
    MJM_DEV real *swap = poly;
    poly = clip;
    clip = swap;
    npoly = nclip;
    nclip = 0;
  }
  V3 p0 = ld3(face1);
  int m = npoly;
  npoly = 0;
  for (int i = 0; i < m; i++)  // only corners at or behind face 1 touch
    if (v_dot(ld3(poly + 3 * i) - p0, n) <= 0) {
      if (npoly != i) st3(poly + 3 * npoly, ld3(poly + 3 * i));
      npoly++;
    }
  if (npoly < 1) return;
  if (npoly > 4) {  // at most four points: the four that span the largest area
    int quad[4];
    mjm_polygon_quad(poly, npoly, quad);
    for (int i = 0; i < 4; i++) mjm_witness_on_face(st, i, ld3(poly + 3 * quad[i]), p0, n, dir);
    st.nx = 4;
    return;
  }
  if (nface2 == 2 && npoly > 2) {  // an edge: its two ends, without repeats
    int best1 = 0, best2 = 1;
    real d = 0;
    for (int i = 0; i < npoly; i++)
      for (int j = i + 1; j < npoly; j++) {
        V3 df = ld3(poly + 3 * j) - ld3(poly + 3 * i);
        real d2 = v_dot(df, df);
        if (d2 > d) { d = d2; best1 = i; best2 = j; }
      }
    mjm_witness_on_face(st, 0, ld3(poly + 3 * best1), p0, n, dir);
    mjm_witness_on_face(st, 1, ld3(poly + 3 * best2), p0, n, dir);
    st.nx = 2;
    return;
  }
  for (int i = 0; i < npoly; i++) mjm_witness_on_face(st, i, ld3(poly + 3 * i), p0, n, dir);
  st.nx = npoly;
}

// multicontact: from the EPA face, find a face of each mesh (or an edge of one and a face of the other)
// that lie against each other, and clip them. Leaves the single EPA point when it finds none.
static void mjm_multicontact(MjmCtx c, MJM_THR MjmCcd &st, int epa_face, MjmShape g1, MjmShape g2) {
  if (!g1.polynum || !g2.polynum) return;
  MJM_DEV real *n1 = c.ws + MJM_W_MC_N1;
  MJM_DEV real *n2 = c.ws + MJM_W_MC_N2;
  MJM_DEV real *endverts = c.ws + MJM_W_MC_END;
  MJM_DEV real *face1 = c.ws + MJM_W_MC_FACE1;
  MJM_DEV real *face2 = c.ws + MJM_W_MC_FACE2;
  MJM_DEV int *idx1 = c.wi + MJM_WI_MC_IDX1;
  MJM_DEV int *idx2 = c.wi + MJM_WI_MC_IDX2;
  MJM_DEV int *vidx = c.wi + MJM_WI_EPA_VIDX;
  int fverts = c.wi[MJM_WI_EPA_FACE + 5 * epa_face];
  int a = mjm_fvert(fverts, 0), b = mjm_fvert(fverts, 1), cc = mjm_fvert(fverts, 2);
  int v1i[3], v2i[3];
  V3 v1[3], v2[3];
  v1i[0] = vidx[2 * a]; v1i[1] = vidx[2 * b]; v1i[2] = vidx[2 * cc];
  v2i[0] = vidx[2 * a + 1]; v2i[1] = vidx[2 * b + 1]; v2i[2] = vidx[2 * cc + 1];
  v1[0] = mjm_pvert1(c, a); v1[1] = mjm_pvert1(c, b); v1[2] = mjm_pvert1(c, cc);
  v2[0] = mjm_pvert2(c, a); v2[1] = mjm_pvert2(c, b); v2[2] = mjm_pvert2(c, cc);
  int nface1 = mjm_simplex_dim(v1i, v1);
  int nface2 = mjm_simplex_dim(v2i, v2);
  int nnorms1 = mjm_mesh_normals(c, nface1, v1i, g1, n1, idx1);
  int nnorms2 = mjm_mesh_normals(c, nface2, v2i, g2, n2, idx2);
  int edgecon1 = 0, edgecon2 = 0, found = 0, i = 0, j = 0;
  for (int p = 0; p < nnorms1 && !found; p++)  // alignedFaces: two faces facing each other
    for (int q = 0; q < nnorms2; q++)
      if (v_dot(ld3(n1 + 3 * p), ld3(n2 + 3 * q)) < -MJM_FACE_TOL) { i = p; j = q; found = 1; break; }
  if (!found) {
    if (nface1 < 3 && nface1 <= nface2) {  // an edge of mesh 1 lying in a face of mesh 2 (alignedFaceEdge)
      nnorms1 = mjm_mesh_edge_normals(c, nface1, g1, v1[0], v1[1], v1i[0], n1, endverts);
      for (int q = 0; q < nnorms2 && !found; q++)
        for (int p = 0; p < nnorms1; p++)
          if (fabs(v_dot(ld3(n1 + 3 * p), ld3(n2 + 3 * q))) < MJM_EDGE_TOL) { i = p; j = q; found = 1; break; }
      if (!found) return;
      edgecon1 = 1;
    } else if (nface2 < 3) {  // an edge of mesh 2 lying in a face of mesh 1
      nnorms2 = mjm_mesh_edge_normals(c, nface2, g2, v2[0], v2[1], v2i[0], n2, endverts);
      for (int p = 0; p < nnorms1 && !found; p++)
        for (int q = 0; q < nnorms2; q++)
          if (fabs(v_dot(ld3(n2 + 3 * q), ld3(n1 + 3 * p))) < MJM_EDGE_TOL) { i = q; j = p; found = 1; break; }
      if (!found) return;
      edgecon2 = 1;
    } else {
      return;
    }
  }
  if (edgecon1) {
    st3(face1, v1[0]);
    st3(face1 + 3, ld3(endverts + 3 * i));
    nface1 = 2;
  } else {
    nface1 = mjm_mesh_face(c, g1, edgecon2 ? idx1[j] : idx1[i], face1);
  }
  if (edgecon2) {
    st3(face2, v2[0]);
    st3(face2 + 3, ld3(endverts + 3 * i));
    nface2 = 2;
  } else {
    nface2 = mjm_mesh_face(c, g2, idx2[j], face2);
  }
  if (edgecon1) {  // clip the edge of mesh 1 against the face of mesh 2: the roles are swapped, so swap back
    V3 nrm = ld3(n2 + 3 * j);
    mjm_polygon_clip(c, st, face2, nface2, face1, nface1, nrm, v_neg(nrm));
    for (int k = 0; k < st.nx; k++) {
      V3 tmp = st.x1[k];
      st.x1[k] = st.x2[k];
      st.x2[k] = tmp;
    }
    return;
  }
  if (edgecon2) {
    V3 nrm = ld3(n1 + 3 * j);
    mjm_polygon_clip(c, st, face1, nface1, face2, nface2, nrm, v_neg(nrm));
    return;
  }
  mjm_polygon_clip(c, st, face1, nface1, face2, nface2, ld3(n1 + 3 * i), ld3(n2 + 3 * j));
}

// ---------------------------------------------------------------- one pair

// mjc_ccd and mjc_penetration: contacts between two convex shapes. Writes up to four points, each with
// its depth and its normal (from shape 1 to shape 2), and returns how many, 0 when the shapes do not
// overlap. With MJM_MULTICCD (the model's multiccd flag, on by default in MuJoCo) two meshes get up to four
// points from face clipping, as in MuJoCo. Any pair with a cylinder gets one point. MuJoCo gives such pairs
// several points when multiccd is on, so they match MuJoCo only with multiccd off.
static int mjm_convex_pair(MjmCtx c, MjmShape g1, MjmShape g2, MJM_THR real *dist, MJM_THR V3 *pos, MJM_THR V3 *normal) {
  int discrete = !g1.cylinder && !g2.cylinder;
  MjmCcd st;
  st.nx = 0;
  st.nsimplex = 0;
  st.iterations = 0;
  st.x1[0] = g1.pos;  // start from the shapes' centres
  st.x2[0] = g2.pos;
  mjm_gjk(c, st, g1, g2, discrete);
  if (!(st.dist[0] <= MJM_CCD_TOLERANCE && st.nsimplex > 1 && !st.separated)) return 0;
  st.dist[0] = 0;  // touching until EPA says how deep
  MjmPoly pt;
  pt.nverts = 0; pt.nfaces = 0; pt.nmap = 0; pt.nedges = 0;
  pt.center = mk3(0, 0, 0);
  pt.w = mk3(0, 0, 0);
  int ret;
  if (st.nsimplex == 2) ret = mjm_polytope2(c, pt, st, g1, g2);
  else if (st.nsimplex == 3) ret = mjm_polytope3(c, pt, st, g1, g2);
  else ret = mjm_polytope4(c, pt, st, g1, g2);
  if (ret) return 0;  // the origin is on the boundary: the shapes only touch
  int face = mjm_epa(c, st, pt, g1, g2, discrete);
  if (MJM_MULTICCD && discrete && face >= 0) mjm_multicontact(c, st, face, g1, g2);
  real min_dist = st.dist[0];
  for (int k = 1; k < st.nx; k++)
    if (st.dist[k] < min_dist) min_dist = st.dist[k];
  if (!(min_dist < 0)) return 0;
  for (int k = 0; k < st.nx; k++) {
    dist[k] = st.dist[k];
    pos[k] = (st.x1[k] + st.x2[k]) * MJM_R(0.5);
    normal[k] = mjm_normalize(st.x1[k] - st.x2[k]);
  }
  return st.nx;
}

// Can two boxes overlap? (separating axis test; a little generous, so a pair that touches is never missed)
static int mjm_boxes_overlap(V3 c1, M3 R1, V3 h1, V3 c2, M3 R2, V3 h2) {
  const real slack = MJM_R(1e-5);
  real R[9], A[9];
  for (int i = 0; i < 3; i++)
    for (int j = 0; j < 3; j++) {  // box 2's axes in box 1's frame
      real s = R1.m[i] * R2.m[j] + R1.m[3 + i] * R2.m[3 + j] + R1.m[6 + i] * R2.m[6 + j];
      R[3 * i + j] = s;
      A[3 * i + j] = fabs(s) + MJM_R(1e-6);
    }
  V3 d = c2 - c1;
  real t[3], a[3], b[3];
  t[0] = v_dot(d, m_col(R1, 0)); t[1] = v_dot(d, m_col(R1, 1)); t[2] = v_dot(d, m_col(R1, 2));
  a[0] = h1.x; a[1] = h1.y; a[2] = h1.z;
  b[0] = h2.x; b[1] = h2.y; b[2] = h2.z;
  for (int i = 0; i < 3; i++)
    if (fabs(t[i]) > a[i] + b[0] * A[3 * i] + b[1] * A[3 * i + 1] + b[2] * A[3 * i + 2] + slack) return 0;
  for (int j = 0; j < 3; j++)
    if (fabs(t[0] * R[j] + t[1] * R[3 + j] + t[2] * R[6 + j]) > a[0] * A[j] + a[1] * A[3 + j] + a[2] * A[6 + j] + b[j] + slack) return 0;
  for (int i = 0; i < 3; i++) {
    int i1 = (i + 1) % 3, i2 = (i + 2) % 3;
    for (int j = 0; j < 3; j++) {
      int j1 = (j + 1) % 3, j2 = (j + 2) % 3;
      real ra = a[i1] * A[3 * i2 + j] + a[i2] * A[3 * i1 + j];
      real rb = b[j1] * A[3 * i + j2] + b[j2] * A[3 * i + j1];
      if (fabs(t[i2] * R[3 * i1 + j] - t[i1] * R[3 * i2 + j]) > ra + rb + slack) return 0;
    }
  }
  return 1;
}

#endif
