// Test a tapered sphere sweep against triangles after broad-phase BVH culling.
// Input is a little-endian header (four uint32 counts), xyz, triangle indices,
// uniform-length curve points, then point radii. Output is one byte per
// segment.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

using V = std::array<double, 3>;
using Tri = std::array<uint32_t, 3>;
V operator+(V a, V b) {
  for (int i = 0; i < 3; ++i)
    a[i] += b[i];
  return a;
}
V operator-(V a, V b) {
  for (int i = 0; i < 3; ++i)
    a[i] -= b[i];
  return a;
}
V operator*(V a, double b) {
  for (double &x : a)
    x *= b;
  return a;
}
double dot(V a, V b) { return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]; }
V cross(V a, V b) {
  return {a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2],
          a[0] * b[1] - a[1] * b[0]};
}
double clamp01(double x) { return std::clamp(x, 0., 1.); }
double norm2(V a) { return dot(a, a); }
double edge_dist(V p, V a, V b) {
  V e = b - a;
  return norm2((p - a) -
               e * clamp01(dot(p - a, e) / std::max(1e-30, norm2(e))));
}
double point_dist(V p, V a, V b, V c) {
  V e = b - a, f = c - a, n = cross(e, f);
  double nn = norm2(n);
  if (nn > 1e-30 && dot(cross(e, p - a), n) >= 0 &&
      dot(cross(c - b, p - b), n) >= 0 && dot(cross(a - c, p - c), n) >= 0) {
    double h = dot(p - a, n);
    return h * h / nn;
  }
  return std::min({edge_dist(p, a, b), edge_dist(p, b, c), edge_dist(p, c, a)});
}
double edge_pair(V p, V q, V a, V b) {
  V e = q - p, f = b - a, r = p - a;
  double ee = norm2(e), ff = norm2(f), ef = dot(e, f), er = dot(e, r),
         fr = dot(f, r);
  double den = ee * ff - ef * ef;
  if (den > 1e-30) {
    double s = (ef * fr - ff * er) / den, t = (ee * fr - ef * er) / den;
    if (s >= 0 && s <= 1 && t >= 0 && t <= 1)
      return norm2(r + e * s - f * t);
  }
  return std::min({edge_dist(p, a, b), edge_dist(q, a, b), edge_dist(a, p, q),
                   edge_dist(b, p, q)});
}
bool touches(V p, V q, double rp, double rq, V a, V b, V c) {
  V n = cross(b - a, c - a), d = q - p;
  double denom = dot(n, d);
  if (std::abs(denom) > 1e-22) {
    double t = dot(a - p, n) / denom;
    if (t >= 0 && t <= 1 && point_dist(p + d * t, a, b, c) < 1e-23)
      return true;
  }
  double minimum = std::min({point_dist(p, a, b, c), point_dist(q, a, b, c),
                             edge_pair(p, q, a, b), edge_pair(p, q, b, c),
                             edge_pair(p, q, c, a)});
  if (minimum > std::max(rp, rq) * std::max(rp, rq))
    return false;
  if (minimum <= std::min(rp, rq) * std::min(rp, rq))
    return true;
  auto separation = [&](double t) {
    return std::sqrt(point_dist(p + d * t, a, b, c)) - rp - t * (rq - rp);
  };
  double lo = 0, hi = 1;
  // Distance to a closed convex triangle minus a linear radius is convex.
  for (int i = 0; i < 36; ++i) {
    double x = (2 * lo + hi) / 3, y = (lo + 2 * hi) / 3;
    if (separation(x) < separation(y))
      hi = y;
    else
      lo = x;
  }
  return std::min({separation(0), separation(1), separation((lo + hi) * .5)}) <=
         1e-10;
}
struct Box {
  V lo = {1e30, 1e30, 1e30}, hi = {-1e30, -1e30, -1e30};
  void add(V p) {
    for (int k = 0; k < 3; ++k) {
      lo[k] = std::min(lo[k], p[k]);
      hi[k] = std::max(hi[k], p[k]);
    }
  }
  bool hit(V p, V q, double r) const {
    double a = 0, b = 1;
    for (int k = 0; k < 3; ++k) {
      double d = q[k] - p[k];
      if (std::abs(d) < 1e-15) {
        if (p[k] < lo[k] - r || p[k] > hi[k] + r)
          return false;
        continue;
      }
      double x = (lo[k] - r - p[k]) / d, y = (hi[k] + r - p[k]) / d;
      if (x > y)
        std::swap(x, y);
      a = std::max(a, x);
      b = std::min(b, y);
      if (a > b)
        return false;
    }
    return true;
  }
};
struct Node {
  Box box;
  int begin, end, left = -1, right = -1;
};
struct Tree {
  std::vector<V> v;
  std::vector<Tri> faces;
  std::vector<int> ids;
  std::vector<Node> nodes;
  int build(int first, int last) {
    Node n{{}, first, last};
    for (int i = first; i < last; ++i)
      for (auto h : faces[ids[i]])
        n.box.add(v[h]);
    int index = int(nodes.size());
    nodes.push_back(n);
    if (last - first > 8) {
      V span = n.box.hi - n.box.lo;
      int axis = int(std::max_element(span.begin(), span.end()) - span.begin());
      int mid = (first + last) / 2;
      auto center = [&](int j) {
        auto t = faces[j];
        return v[t[0]][axis] + v[t[1]][axis] + v[t[2]][axis];
      };
      std::nth_element(ids.begin() + first, ids.begin() + mid,
                       ids.begin() + last,
                       [&](int a, int b) { return center(a) < center(b); });
      int left = build(first, mid), right = build(mid, last);
      nodes[index].left = left;
      nodes[index].right = right;
    }
    return index;
  }
  static double bound2(const Box &box, V p) {
    double sum = 0;
    for (int i = 0; i < 3; ++i) {
      double d = std::max({0., box.lo[i] - p[i], p[i] - box.hi[i]});
      sum += d * d;
    }
    return sum;
  }
  void closest(int index, V p, double &best, int &face) const {
    const auto &node = nodes[index];
    if (bound2(node.box, p) > best)
      return;
    if (node.left < 0) {
      for (int j = node.begin; j < node.end; ++j) {
        int id = ids[j];
        auto tri = faces[id];
        double d = point_dist(p, v[tri[0]], v[tri[1]], v[tri[2]]);
        if (d < best) {
          best = d;
          face = id;
        }
      }
    } else {
      int l = node.left, r = node.right;
      if (bound2(nodes[r].box, p) < bound2(nodes[l].box, p))
        std::swap(l, r);
      closest(l, p, best, face);
      closest(r, p, best, face);
    }
  }
  bool hit(int index, V p, V q, double r, double s) const {
    const auto &node = nodes[index];
    if (!node.box.hit(p, q, std::max(r, s)))
      return false;
    if (node.left >= 0)
      return hit(node.left, p, q, r, s) || hit(node.right, p, q, r, s);
    for (int i = node.begin; i < node.end; ++i) {
      auto t = faces[ids[i]];
      if (touches(p, q, r, s, v[t[0]], v[t[1]], v[t[2]]))
        return true;
    }
    return false;
  }
};
template <class T> std::vector<T> read(std::istream &f, size_t n) {
  std::vector<T> a(n);
  f.read(reinterpret_cast<char *>(a.data()), sizeof(T) * n);
  if (!f)
    throw std::runtime_error("Incomplete geometry");
  return a;
}
int main(int argc, char **argv) try {
  if (argc != 3 && argc != 4)
    return 2;
  std::ifstream f(argv[1], std::ios::binary);
  auto h = read<uint32_t>(f, 4);
  if (!h[0] || !h[1] || !h[3] || uint64_t(h[2]) * h[3] > 10000000)
    return 3;
  Tree tree;
  using F = std::array<float, 3>;
  for (auto p : read<F>(f, h[0]))
    tree.v.push_back({p[0], p[1], p[2]});
  tree.faces = read<Tri>(f, h[1]);
  for (auto t : tree.faces)
    for (auto id : t)
      if (id >= h[0])
        return 4;
  tree.ids.resize(h[1]);
  std::iota(tree.ids.begin(), tree.ids.end(), 0);
  tree.build(0, h[1]);
  size_t count = size_t(h[2]) * h[3];
  auto xyz = read<F>(f, count);
  std::ofstream dst(argv[2], std::ios::binary);
  const std::string mode = argc == 4 ? argv[3] : "seated";
  if (mode == "nearest") {
    for (auto a : xyz) {
      double best = std::numeric_limits<double>::infinity();
      int face = -1;
      tree.closest(0, {a[0], a[1], a[2]}, best, face);
      dst.write(reinterpret_cast<const char *>(&face), 4);
    }
    return dst ? 0 : 5;
  }
  if (mode != "seated" && mode != "full")
    return 2;
  const double follicle = mode == "full" ? 0.0 : .0005;
  auto radius = read<float>(f, count);
  for (size_t i = 0; i < h[2]; ++i) {
    double arc = 0;
    for (unsigned j = 0; j < h[3] - 1; ++j) {
      size_t k = i * h[3] + j;
      F a = xyz[k], b = xyz[k + 1];
      V p = {a[0], a[1], a[2]}, q = {b[0], b[1], b[2]};
      double l = std::sqrt(norm2(q - p));
      // Roots are seated in the scalp. Examine the full swept radius from
      // 0.5 mm along the fibre onward; centerline crossings are tested
      // separately.
      double t = clamp01((follicle - arc) / std::max(l, 1e-20));
      bool hit = t < 1 && tree.hit(0, p + (q - p) * t, q,
                                   (1 - t) * radius[k] + t * radius[k + 1],
                                   radius[k + 1]);
      dst.put(hit ? 1 : 0);
      arc += l;
    }
  }
  return dst ? 0 : 5;
} catch (const std::exception &e) {
  std::fprintf(stderr, "%s\n", e.what());
  return 6;
}
