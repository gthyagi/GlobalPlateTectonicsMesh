#include <algorithm>
#include <cmath>
struct V {
  double x, y, z;
  V operator+(V b) const { return {x + b.x, y + b.y, z + b.z}; }
  V operator-(V b) const { return {x - b.x, y - b.y, z - b.z}; }
  V operator*(double k) const { return {x * k, y * k, z * k}; }
  double dot(V b) const { return x * b.x + y * b.y + z * b.z; }
  V cross(V b) const {
    return {y * b.z - z * b.y, z * b.x - x * b.z, x * b.y - y * b.x};
  }
  double norm() const { return dot(*this) + 1e-24; }
  void operator+=(V b) { *this = *this + b; }
  void operator-=(V b) { *this = *this - b; }
};
// Squared shortfalls at every corner, with analytic gradients for L-BFGS.
extern "C" double loss(V *x, V *g, int *t, int nt, int *f, int nf, int *e,
                       int ne, double h, double *q, double *sj) {
  double L = 0;
  for (int i = 0; i < nt; i++, t += 4) {
    V a = x[t[1]] - x[t[0]], b = x[t[2]] - x[t[0]], c = x[t[3]] - x[t[0]],
      d = b - a, u = c - a, v = c - b;
    V da = b.cross(c);
    double D = da.dot(a), A = a.norm(), B = b.norm(), C = c.norm(),
           E = d.norm(), U = u.norm(), W = v.norm();
    double p[4] = {A * B * C, A * E * U, B * E * W, C * U * W};
    double m = std::max(std::max(p[0], p[1]), std::max(p[2], p[3]));
    if (q)
      q[i] = D * sqrt(2. / m);
    if (D > 0 && 2 * D * D >= h * h * m)
      continue;
    double l[4] = {}, dd = 0;
    for (int j = 0; j < 4; j++) {
      double r = sqrt(2. / p[j]), s = D * r;
      if (s >= h)
        continue;
      double k = s - h;
      L += 0.5 * k * k;
      dd += k * r;
      l[j] = k * s;
    }
    V ab = d * ((l[1] + l[2]) / E), ac = u * ((l[1] + l[3]) / U),
      bc = v * ((l[2] + l[3]) / W);
    V ga = da * dd - a * ((l[0] + l[1]) / A) + ab + ac;
    V gb = c.cross(a) * dd - b * ((l[0] + l[2]) / B) - ab + bc;
    V gc = a.cross(b) * dd - c * ((l[0] + l[3]) / C) - ac - bc;
    g[t[0]] -= ga + gb + gc;
    g[t[1]] += ga;
    g[t[2]] += gb;
    g[t[3]] += gc;
  }
  for (int i = 0; i < nf; i++, f += 3) {
    V a = x[f[1]] - x[f[0]], b = x[f[2]] - x[f[0]], c = b - a, n = a.cross(b);
    double A = a.norm(), B = b.norm(), C = c.norm(), N = n.norm(),
           p[3] = {A * B, A * C, B * C};
    double M = std::max(p[0], std::max(p[1], p[2]));
    if (sj)
      sj[i] = sqrt(4 * N / (3 * M));
    if (4 * N > 3 * h * h * M)
      continue;
    double l[3] = {}, dd = 0;
    for (int j = 0; j < 3; j++) {
      double s = sqrt(4 * N / (3 * p[j]));
      if (s >= h)
        continue;
      double k = s - h;
      L += k * k;
      l[j] = 2 * k * s;
      dd += l[j] / N;
    }
    V ab = c * ((l[1] + l[2]) / C);
    V ga = b.cross(n) * dd - a * ((l[0] + l[1]) / A) + ab,
      gb = n.cross(a) * dd - b * ((l[0] + l[2]) / B) - ab;
    g[f[0]] -= ga + gb;
    g[f[1]] += ga;
    g[f[2]] += gb;
  }
  for (int i = 0; i < ne; i++, e += 2) {
    V a = x[e[1]] - x[e[0]];
    double n = sqrt(a.norm()), k = n - 2.495;
    if (k <= 0)
      continue;
    L += .5 * k * k;
    V v = a * (k / n);
    g[e[0]] -= v;
    g[e[1]] += v;
  }
  return L;
}
#include <array>
#include <vector>
using namespace std;
using Tet = array<int, 4>;
static double det(V *x, Tet z) {
  V a = x[z[1]] - x[z[0]], b = x[z[2]] - x[z[0]], c = x[z[3]] - x[z[0]];
  return a.dot(b.cross(c));
}
static double score(V *x, Tet z) {
  V a = x[z[1]] - x[z[0]], b = x[z[2]] - x[z[0]], c = x[z[3]] - x[z[0]];
  double A = a.norm(), B = b.norm(), C = c.norm(), D = (b - a).norm(),
         E = (c - a).norm(), F = (c - b).norm();
  return a.dot(b.cross(c)) *
         sqrt(2. / max({A * B * C, A * D * E, B * D * F, C * E * F}));
}
static bool has(Tet t, int v) { return find(t.begin(), t.end(), v) != t.end(); }
// Disjoint single-material cavities. Try interior collapse, 2-3 flip and edge
// fan replacement. Output capacity is 26 cells per candidate. Never remove a
// labelled vertex.
extern "C" int swapcells(V *x, int nx, Tet *t, int n, int *r, int ns, int *bad,
                         int m, double goal, double *q, int *dead, Tet *out,
                         int *labels) {
  vector<int> first(nx, -1), next(4 * n);
  for (int i = 0; i < n; i++)
    for (int j = 0; j < 4; j++) {
      int v = t[i][j];
      next[4 * i + j] = first[v];
      first[v] = 4 * i + j;
    }
  int count = 0;
  for (int z = 0; z < m; z++) {
    int id = bad[z];
    if (dead[id])
      continue;
    Tet seed = t[id];
    vector<int> star, remove;
    vector<Tet> tmp, add;
    double best = 1e-10;
    auto err = [&](double val) {
      double d = max(goal - val, 0.);
      return d * d + 1e-6;
    };
    auto tryit = [&]() {
      double gain = 0, vol = 0, worst = 1;
      for (int j : star) {
        gain += err(q[j]);
        vol += det(x, t[j]);
        worst = min(worst, q[j]);
      }
      for (auto &cell : tmp) {
        double d = det(x, cell);
        if (d < 0) {
          swap(cell[0], cell[1]);
          d = -d;
        }
        vol -= d;
        double a = score(x, cell);
        if (a < min(0.08, .9 * max(0., worst)))
          return;
        gain -= err(a);
        if (gain <= best)
          return;
      }
      if (abs(vol) > 1e-8 * max(1., abs(det(x, seed))))
        return;
      if (gain > best) {
        best = gain;
        remove = star;
        add = tmp;
      }
    };
    for (int j = 0; j < 4; j++) {
      int a = seed[j], b = seed[(j + 1) % 4], c = seed[(j + 2) % 4],
          d = seed[(j + 3) % 4];
      if (a >= ns) {
        star.clear();
        for (int k = first[a]; k != -1; k = next[k]) {
          int h = k / 4;
          if (dead[h] || r[h] != r[id]) {
            star.clear();
            break;
          }
          star.push_back(h);
        }
        if (!star.empty()) {
          for (int u : seed)
            if (u != a) {
              tmp.clear();
              for (int h : star)
                if (!has(t[h], u)) {
                  Tet cell = t[h];
                  for (int &v : cell)
                    if (v == a)
                      v = u;
                  if (det(x, cell) <= 0) {
                    tmp.clear();
                    break;
                  }
                  tmp.push_back(cell);
                }
              if (!tmp.empty())
                tryit();
            }
        }
      }
      for (int k = first[b]; k != -1; k = next[k]) {
        int h = k / 4;
        if (h == id || dead[h] || r[h] != r[id] || !has(t[h], c) ||
            !has(t[h], d))
          continue;
        for (int v : t[h])
          if (v != b && v != c && v != d) {
            star = {id, h};
            tmp = {{a, v, b, c}, {a, v, c, d}, {a, v, d, b}};
            tryit();
          }
      }
      for (int l = j + 1; l < 4; l++) {
        b = seed[l];
        star.clear();
        vector<array<int, 2>> links;
        for (int k = first[a]; k != -1; k = next[k]) {
          int h = k / 4;
          if (!has(t[h], b))
            continue;
          if (dead[h] || r[h] != r[id]) {
            star.clear();
            break;
          }
          star.push_back(h);
          array<int, 2> pair;
          int u = 0;
          for (int e : t[h])
            if (e != a && e != b)
              pair[u++] = e;
          links.push_back(pair);
        }
        int num = star.size();
        if (num < 3 || num > 14)
          continue;
        vector<int> ring = {links.back()[0], links.back()[1]};
        links.pop_back();
        while (!links.empty()) {
          int k = 0;
          while (k < links.size() && links[k][0] != ring.back() &&
                 links[k][1] != ring.back())
            k++;
          if (k == links.size())
            break;
          ring.push_back(links[k][0] ^ links[k][1] ^ ring.back());
          links.erase(links.begin() + k);
        }
        if (!links.empty() || ring.back() != ring.front())
          continue;
        ring.pop_back();
        for (int k = 0; k < max(1, num - 2); k++) {
          tmp.clear();
          for (int h = 1; h < num - 1; h++)
            for (int v : {a, b})
              tmp.push_back({v, ring[0], ring[h], ring[h + 1]});
          tryit();
          rotate(ring.begin(), ring.begin() + 1, ring.end());
        }
      }
    }
    if (count + add.size() > 26ULL * m)
      continue;
    for (int h : remove)
      dead[h] = 1;
    for (auto &cell : add) {
      out[count] = cell;
      labels[count++] = r[id];
    }
  }
  return count;
}
