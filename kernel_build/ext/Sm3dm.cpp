// Rhino .3dm files (openNURBS) for the Blender add-on: read a model into plain
// Python data, and write plain Python data as a model.
//
// Only this file includes opennurbs.h; it never includes SMLib's headers (the
// two libraries' macros and typedefs stay apart). The Python side builds kernel
// geometry from the data read here, and fills the data written here from the
// kernel (blender_nurbs/rhino_import.py, rhino_export.py).
//
// NURBS data is exchanged as dicts:
//   curve   {"dim", "degree", "points": [(x, y, z)], "weights": [] | [w],
//            "knots": full knot vector (n + p + 1), "closed", "periodic"}
//   surface {"degree_u", "degree_v", "count_u", "count_v",
//            "points": [(x, y, z)] u-major (i over u, j over v), "weights",
//            "knots_u", "knots_v", "closed_u", "closed_v"}
// Points are Euclidean, weights separate ("weights" empty when not rational).
// openNURBS keeps n + p - 1 knots (no superfluous end knots): one knot is
// added at each end on the way out and dropped on the way in. Geometry read
// for kernel use is clamped (ON_NurbsCurve::ClampEnd), exactly.

#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <map>
#include <cwctype>
#include <memory>
#include <set>
#include <string>
#include <tuple>
#include <unordered_map>
#include <vector>

#include "opennurbs.h"

namespace py = pybind11;

namespace
{

std::string utf8(const ON_wString& w)
{
    const ON_String s(w);
    const char* p = s.Array();
    return p ? std::string(p) : std::string();
}

ON_wString wide(const std::string& s)
{
    return ON_wString(s.c_str());
}

std::string id_str(const ON_UUID& id)
{
    char s[64] = {0};
    ON_UuidToString(id, s);
    return std::string(s);
}

py::tuple color_tuple(const ON_Color& c)
{
    return py::make_tuple(c.FractionRed(), c.FractionGreen(), c.FractionBlue(), 1.0 - c.FractionAlpha());
}

ON_Color color_from(py::handle h)
{
    auto t = h.cast<std::vector<double>>();
    auto b = [](double x) { return (int)std::lround(std::max(0.0, std::min(1.0, x)) * 255.0); };
    return ON_Color(b(t.size() > 0 ? t[0] : 0.0), b(t.size() > 1 ? t[1] : 0.0), b(t.size() > 2 ? t[2] : 0.0));
}

std::string text_of(const ON_wString& log)
{
    std::string s = utf8(log);
    while (!s.empty() && (s.back() == '\n' || s.back() == ' '))
        s.pop_back();
    return s;
}

// ---------------------------------------------------------------------------
// NURBS -> dict
// ---------------------------------------------------------------------------

py::list full_knots(const double* k, int count)
{
    py::list out;
    if (count <= 0)
        return out;
    out.append(k[0]);
    for (int i = 0; i < count; ++i)
        out.append(k[i]);
    out.append(k[count - 1]);
    return out;
}

py::dict curve_dict(const ON_NurbsCurve& c)
{
    py::dict d;
    py::list pts, w;
    for (int i = 0; i < c.CVCount(); ++i)
    {
        ON_3dPoint p;
        c.GetCV(i, p);
        pts.append(py::make_tuple(p.x, p.y, p.z));
        if (c.IsRational())
            w.append(c.Weight(i));
    }
    d["dim"] = c.Dimension();
    d["degree"] = c.Degree();
    d["points"] = pts;
    d["weights"] = w;
    d["knots"] = full_knots(c.m_knot, c.KnotCount());
    d["closed"] = c.IsClosed();
    d["periodic"] = c.IsPeriodic();
    return d;
}

// Clamped NURBS form of any curve (proxies, arcs, polycurves, trims, edges).
py::object nurbs_curve(const ON_Curve& c, bool keep_periodic = false)
{
    ON_NurbsCurve nc;
    if (!c.GetNurbForm(nc))
        return py::none();
    py::dict raw;
    const bool periodic = keep_periodic && nc.IsPeriodic();
    if (periodic)
        raw = curve_dict(nc);
    nc.ClampEnd(2);
    py::dict d = curve_dict(nc);
    if (periodic)
        d["periodic_form"] = raw;
    return d;
}

py::dict surface_dict(const ON_NurbsSurface& s)
{
    py::dict d;
    py::list pts, w;
    for (int i = 0; i < s.CVCount(0); ++i)
        for (int j = 0; j < s.CVCount(1); ++j)
        {
            ON_3dPoint p;
            s.GetCV(i, j, p);
            pts.append(py::make_tuple(p.x, p.y, p.z));
            if (s.IsRational())
                w.append(s.Weight(i, j));
        }
    d["degree_u"] = s.Degree(0);
    d["degree_v"] = s.Degree(1);
    d["count_u"] = s.CVCount(0);
    d["count_v"] = s.CVCount(1);
    d["points"] = pts;
    d["weights"] = w;
    d["knots_u"] = full_knots(s.m_knot[0], s.KnotCount(0));
    d["knots_v"] = full_knots(s.m_knot[1], s.KnotCount(1));
    d["closed_u"] = s.IsClosed(0);
    d["closed_v"] = s.IsClosed(1);
    return d;
}

// ---------------------------------------------------------------------------
// openNURBS geometry -> dict
// ---------------------------------------------------------------------------

py::dict brep_dict(const ON_Brep& b)
{
    py::dict d;
    py::list surfaces, vertices, edges, trims, loops, faces;
    std::vector<char> reparam(b.m_S.Count(), 0);
    for (int si = 0; si < b.m_S.Count(); ++si)
    {
        const ON_Surface* s = b.m_S[si];
        ON_NurbsSurface ns;
        const int rc = s ? s->GetNurbForm(ns) : 0;
        if (rc == 0)
        {
            surfaces.append(py::none());
            continue;
        }
        // trims live in the surface's own parameter space: a NURBS form with
        // another parameterization (rc 2, e.g. a revolution's angle) gets each
        // trim also as points mapped into the NURBS form's (u, v) ("nurbs_uv")
        ns.ClampEnd(0, 2);
        ns.ClampEnd(1, 2);
        py::dict sd = surface_dict(ns);
        sd["reparametrized"] = rc == 2;
        reparam[si] = rc == 2;
        sd["type"] = std::string(s->ClassId()->ClassName());
        surfaces.append(sd);
    }
    for (int vi = 0; vi < b.m_V.Count(); ++vi)
    {
        const ON_BrepVertex& v = b.m_V[vi];
        const double tol = v.m_tolerance == ON_UNSET_VALUE ? 0.0 : v.m_tolerance;
        vertices.append(py::make_tuple(v.point.x, v.point.y, v.point.z, tol));
    }
    for (int ei = 0; ei < b.m_E.Count(); ++ei)
    {
        const ON_BrepEdge& e = b.m_E[ei];
        py::dict ed;
        ed["curve"] = nurbs_curve(e);
        ed["v"] = py::make_tuple(e.m_vi[0], e.m_vi[1]);
        ed["tol"] = e.m_tolerance == ON_UNSET_VALUE ? 0.0 : e.m_tolerance;
        py::list ti;
        for (int k = 0; k < e.m_ti.Count(); ++k)
            ti.append(e.m_ti[k]);
        ed["trims"] = ti;
        edges.append(ed);
    }
    for (int ti = 0; ti < b.m_T.Count(); ++ti)
    {
        const ON_BrepTrim& t = b.m_T[ti];
        py::dict td;
        td["curve"] = nurbs_curve(t);
        td["edge"] = t.m_ei;
        td["rev3d"] = t.m_bRev3d;
        td["type"] = (int)t.m_type;
        td["iso"] = (int)t.m_iso;
        td["loop"] = t.m_li;
        td["v"] = py::make_tuple(t.m_vi[0], t.m_vi[1]);
        const int fi = t.m_li >= 0 && t.m_li < b.m_L.Count() ? b.m_L[t.m_li].m_fi : -1;
        const int si = fi >= 0 && fi < b.m_F.Count() ? b.m_F[fi].m_si : -1;
        if (si >= 0 && si < (int)reparam.size() && reparam[si])
        {
            const ON_Surface* srf = b.m_S[si];
            const ON_Interval dom = t.Domain();
            const int n = std::min(400, std::max(16, 8 * t.SpanCount()));
            py::list nuv;
            bool ok = true;
            for (int k = 0; k <= n && ok; ++k)
            {
                const ON_3dPoint q = t.PointAt(dom.ParameterAt((double)k / n));
                double u = 0.0, v = 0.0;
                ok = srf->GetNurbFormParameterFromSurfaceParameter(q.x, q.y, &u, &v);
                nuv.append(py::make_tuple(u, v));
            }
            if (ok)
                td["nurbs_uv"] = nuv;
        }
        trims.append(td);
    }
    for (int li = 0; li < b.m_L.Count(); ++li)
    {
        const ON_BrepLoop& l = b.m_L[li];
        py::dict ld;
        ld["type"] = (int)l.m_type;
        ld["face"] = l.m_fi;
        py::list ti;
        for (int k = 0; k < l.m_ti.Count(); ++k)
            ti.append(l.m_ti[k]);
        ld["trims"] = ti;
        loops.append(ld);
    }
    for (int fi = 0; fi < b.m_F.Count(); ++fi)
    {
        const ON_BrepFace& f = b.m_F[fi];
        py::dict fd;
        fd["surface"] = f.m_si;
        fd["rev"] = f.m_bRev;
        py::list li;
        for (int k = 0; k < f.m_li.Count(); ++k)
            li.append(f.m_li[k]);
        fd["loops"] = li;
        fd["is_surface"] = b.FaceIsSurface(fi);
        faces.append(fd);
    }
    d["surfaces"] = surfaces;
    d["vertices"] = vertices;
    d["edges"] = edges;
    d["trims"] = trims;
    d["loops"] = loops;
    d["faces"] = faces;
    d["solid"] = b.IsSolid();
    d["valid"] = b.IsValid();
    return d;
}

// Large data goes to Python as numpy arrays, not lists of tuples: a SpaceMusic export holds millions of
// points and mesh vertices, and hundreds of thousands of block instances.
py::array_t<double> points_array(int n, const std::function<ON_3dPoint(int)>& at)
{
    py::array_t<double> a({(py::ssize_t)n, (py::ssize_t)3});
    auto r = a.mutable_unchecked<2>();
    for (int i = 0; i < n; ++i)
    {
        const ON_3dPoint p = at(i);
        r(i, 0) = p.x;
        r(i, 1) = p.y;
        r(i, 2) = p.z;
    }
    return a;
}

// {"vertices": (n, 3) float64, "faces": (m, 4) int32 (a triangle's 4th index -1), "uvs": (n, 2) or (0, 2)}
py::dict mesh_dict(const ON_Mesh& m)
{
    py::dict d;
    d["vertices"] = points_array(m.VertexCount(), [&](int i) { return ON_3dPoint(m.Vertex(i)); });
    py::array_t<int> f({(py::ssize_t)m.FaceCount(), (py::ssize_t)4});
    auto fr = f.mutable_unchecked<2>();
    for (int i = 0; i < m.FaceCount(); ++i)
    {
        const ON_MeshFace& q = m.m_F[i];
        fr(i, 0) = q.vi[0];
        fr(i, 1) = q.vi[1];
        fr(i, 2) = q.vi[2];
        fr(i, 3) = q.IsTriangle() ? -1 : q.vi[3];
    }
    const int nt = m.HasTextureCoordinates() ? m.m_T.Count() : 0;
    py::array_t<double> uv({(py::ssize_t)nt, (py::ssize_t)2});
    auto ur = uv.mutable_unchecked<2>();
    for (int i = 0; i < nt; ++i)
    {
        ur(i, 0) = m.m_T[i].x;
        ur(i, 1) = m.m_T[i].y;
    }
    d["faces"] = f;
    d["uvs"] = uv;
    return d;
}

py::dict subd_dict(const ON_SubD& s)
{
    // the control net: vertices, faces, creased edges and corner vertices
    py::dict d;
    py::list verts, faces, creases, corners;
    std::unordered_map<unsigned int, int> index;
    ON_SubDVertexIterator vit = s.VertexIterator();
    for (const ON_SubDVertex* v = vit.FirstVertex(); v != nullptr; v = vit.NextVertex())
    {
        const int i = (int)index.size();
        index[v->m_id] = i;
        const ON_3dPoint p = v->ControlNetPoint();
        verts.append(py::make_tuple(p.x, p.y, p.z));
        if (v->IsCorner())
            corners.append(i);
    }
    ON_SubDFaceIterator fit = s.FaceIterator();
    for (const ON_SubDFace* f = fit.FirstFace(); f != nullptr; f = fit.NextFace())
    {
        py::list fv;
        for (unsigned int k = 0; k < f->EdgeCount(); ++k)
        {
            const ON_SubDVertex* v = f->Vertex(k);
            if (v != nullptr)
                fv.append(index[v->m_id]);
        }
        faces.append(fv);
    }
    ON_SubDEdgeIterator eit = s.EdgeIterator();
    for (const ON_SubDEdge* e = eit.FirstEdge(); e != nullptr; e = eit.NextEdge())
    {
        if (!e->IsCrease())
            continue;
        const ON_SubDVertex* a = e->Vertex(0);
        const ON_SubDVertex* b = e->Vertex(1);
        if (a && b)
            creases.append(py::make_tuple(index[a->m_id], index[b->m_id]));
    }
    d["vertices"] = verts;
    d["faces"] = faces;
    d["creases"] = creases;
    d["corners"] = corners;
    return d;
}

py::list xform_rows(const ON_Xform& x)
{
    py::list rows;
    for (int i = 0; i < 4; ++i)
        rows.append(py::make_tuple(x.m_xform[i][0], x.m_xform[i][1], x.m_xform[i][2], x.m_xform[i][3]));
    return rows;
}

// The render meshes Rhino saved with a brep (one per face) or an extrusion (one); false when one is missing.
bool saved_parts(const ON_Geometry* g, std::vector<const ON_Mesh*>& parts)
{
    auto take = [&](const ON_Mesh* m) {
        if (m == nullptr || m->VertexCount() == 0 || m->FaceCount() == 0)
            return false;
        parts.push_back(m);
        return true;
    };
    if (const ON_Brep* b = ON_Brep::Cast(g))
    {
        for (int fi = 0; fi < b->m_F.Count(); ++fi)
            if (!take(b->m_F[fi].Mesh(ON::render_mesh)))
                return false;
    }
    else if (const ON_Extrusion* x = ON_Extrusion::Cast(g))
    {
        if (!take(x->Mesh(ON::render_mesh)))
            return false;
    }
    return !parts.empty();
}

// The display mesh Rhino saved with a brep or extrusion (its render mesh), all faces joined:
// {"vertices": (n, 3) float64, "normals": (n, 3) float32 or (0, 3), "faces": (m, 4) int32 (a triangle's
// 4th index -1), "face_index": (m,) int32 (the brep face of each polygon; 0 for an extrusion)}; None when a
// face has none (a file saved without them). Rhino draws these on open: meshing the exact faces again takes
// far longer (minutes for a file with thousands of bodies).
py::object saved_mesh(const ON_Geometry* g)
{
    std::vector<const ON_Mesh*> parts;
    if (!saved_parts(g, parts))
        return py::none();
    py::ssize_t nv = 0, nf = 0;
    bool normals = true;
    for (const ON_Mesh* m : parts)
    {
        nv += m->VertexCount();
        nf += m->FaceCount();
        normals = normals && m->HasVertexNormals() && m->m_N.Count() == m->VertexCount();
    }
    py::array_t<double> V({nv, (py::ssize_t)3});
    py::array_t<float> N({normals ? nv : (py::ssize_t)0, (py::ssize_t)3});
    py::array_t<int> F({nf, (py::ssize_t)4});
    py::array_t<int> FI(nf);
    auto vr = V.mutable_unchecked<2>();
    auto nr = N.mutable_unchecked<2>();
    auto fr = F.mutable_unchecked<2>();
    auto fir = FI.mutable_unchecked<1>();
    const bool brep = ON_Brep::Cast(g) != nullptr;
    py::ssize_t vo = 0, fo = 0;
    for (size_t pi = 0; pi < parts.size(); ++pi)
    {
        const ON_Mesh* m = parts[pi];
        for (int i = 0; i < m->FaceCount(); ++i)
            fir(fo + i) = brep ? (int)pi : 0;
        const int n = m->VertexCount();
        for (int i = 0; i < n; ++i)
        {
            const ON_3dPoint p = m->Vertex(i);
            vr(vo + i, 0) = p.x;
            vr(vo + i, 1) = p.y;
            vr(vo + i, 2) = p.z;
            if (normals)
            {
                const ON_3fVector& q = m->m_N[i];
                nr(vo + i, 0) = q.x;
                nr(vo + i, 1) = q.y;
                nr(vo + i, 2) = q.z;
            }
        }
        for (int i = 0; i < m->FaceCount(); ++i)
        {
            const ON_MeshFace& q = m->m_F[i];
            fr(fo + i, 0) = (int)(vo + q.vi[0]);
            fr(fo + i, 1) = (int)(vo + q.vi[1]);
            fr(fo + i, 2) = (int)(vo + q.vi[2]);
            fr(fo + i, 3) = q.IsTriangle() ? -1 : (int)(vo + q.vi[3]);
        }
        vo += n;
        fo += m->FaceCount();
    }
    py::dict d;
    d["vertices"] = V;
    d["normals"] = N;
    d["faces"] = F;
    d["face_index"] = FI;
    return d;
}

// An object as openNURBS bytes, as rhino3dm encodes one (an 8-byte header: the archive's 3dm and openNURBS
// versions), without render or analysis meshes. The add-on keeps a body this way until a tool needs it, and
// writes one that was never built back unchanged.
py::bytes object_bytes(const ON_Object& obj)
{
    const int version = ON_BinaryArchive::CurrentArchiveVersion();
    ON_Write3dmBufferArchive ar(0, 0, version, ON::Version());
    ar.EnableSave3dmRenderMeshes(0xFFFFFFFFu, false);
    ar.EnableSave3dmAnalysisMeshes(0xFFFFFFFFu, false);
    if (!ar.WriteObject(obj))
        throw std::runtime_error("could not write the object to memory");
    const std::int32_t v = version;
    const std::uint32_t on = ON::Version();
    std::string out(8 + ar.SizeOfArchive(), '\0');
    std::memcpy(&out[0], &v, 4);
    std::memcpy(&out[4], &on, 4);
    std::memcpy(&out[8], ar.Buffer(), ar.SizeOfArchive());
    return py::bytes(out);
}

std::unique_ptr<ON_Object> object_from_bytes(const std::string& s)
{
    if (s.size() < 8)
        throw std::invalid_argument("not an object's openNURBS bytes");
    std::int32_t v = 0;
    std::uint32_t on = 0;
    std::memcpy(&v, s.data(), 4);
    std::memcpy(&on, s.data() + 4, 4);
    ON_Read3dmBufferArchive ar(s.size() - 8, s.data() + 8, false, v, on);
    ON_Object* p = nullptr;
    if (ar.ReadObject(&p) != 1 || p == nullptr)
    {
        delete p;
        throw std::runtime_error("could not read the object's openNURBS bytes");
    }
    return std::unique_ptr<ON_Object>(p);
}

// A brep's edges as polylines, for drawing only: {"points": (n, 3), "counts": (edges,)}. A degree-1 edge is
// its control points (exact); others 40 even samples plus their corners (knots of full multiplicity).
py::dict edge_lines(const ON_Brep& b)
{
    std::vector<double> P;
    py::array_t<int> counts(b.m_E.Count());
    auto cr = counts.mutable_unchecked<1>();
    for (int ei = 0; ei < b.m_E.Count(); ++ei)
    {
        const size_t before = P.size();
        ON_NurbsCurve nc;
        if (b.m_E[ei].GetNurbForm(nc) && nc.m_order >= 2)
        {
            auto put = [&](const ON_3dPoint& p) { P.push_back(p.x); P.push_back(p.y); P.push_back(p.z); };
            if (nc.m_order == 2)
                for (int i = 0; i < nc.m_cv_count; ++i)
                {
                    ON_3dPoint p;
                    nc.GetCV(i, p);
                    put(p);
                }
            else
            {
                const ON_Interval dom = nc.Domain();
                std::vector<double> ts;
                for (int i = 0; i < 40; ++i)
                    ts.push_back(dom.ParameterAt(i / 39.0));
                const int deg = nc.m_order - 1;
                for (int i = 0; i < nc.KnotCount();)
                {
                    const int m = nc.KnotMultiplicity(i);
                    const double t = nc.m_knot[i];
                    if (m >= deg && t > dom[0] && t < dom[1])
                        ts.push_back(t);
                    i += std::max(m, 1);
                }
                std::sort(ts.begin(), ts.end());
                for (double t : ts)
                    put(nc.PointAt(t));
            }
        }
        cr(ei) = (int)((P.size() - before) / 3);
    }
    py::array_t<double> pts({(py::ssize_t)(P.size() / 3), (py::ssize_t)3});
    if (!P.empty())
        std::memcpy(pts.mutable_data(), P.data(), P.size() * sizeof(double));
    py::dict d;
    d["points"] = pts;
    d["counts"] = counts;
    return d;
}

// Each face's control net, for drawing only: [{"nu", "nv", "f", "p": (nu * nv, 3)}], u-major.
py::list face_nets(const ON_Brep& b)
{
    py::list nets;
    for (int fi = 0; fi < b.m_F.Count(); ++fi)
    {
        const int si = b.m_F[fi].m_si;
        const ON_Surface* s = si >= 0 && si < b.m_S.Count() ? b.m_S[si] : nullptr;
        ON_NurbsSurface ns;
        if (s == nullptr || !s->GetNurbForm(ns))
            continue;
        const int nu = ns.CVCount(0), nv = ns.CVCount(1);
        py::array_t<double> p({(py::ssize_t)nu * nv, (py::ssize_t)3});
        auto r = p.mutable_unchecked<2>();
        for (int i = 0; i < nu; ++i)
            for (int j = 0; j < nv; ++j)
            {
                ON_3dPoint q;
                ns.GetCV(i, j, q);
                r(i * nv + j, 0) = q.x;
                r(i * nv + j, 1) = q.y;
                r(i * nv + j, 2) = q.z;
            }
        py::dict d;
        d["nu"] = nu;
        d["nv"] = nv;
        d["f"] = fi;
        d["p"] = p;
        nets.append(d);
    }
    return nets;
}

// A brep or extrusion kept as Rhino wrote it, to be built when a tool needs it: its bytes, Rhino's saved
// mesh, its edges and control nets for drawing, and what the import and the sidebar say about it. Not for a
// body without a saved mesh (it has to be meshed, so it is built at once) or one with no brep form.
bool lazy_entry(const ON_Geometry* g, py::dict& o)
{
    if (ON_Brep::Cast(g) == nullptr && ON_Extrusion::Cast(g) == nullptr)
        return false;
    py::object mesh = saved_mesh(g);
    if (mesh.is_none())
        return false;
    const ON_Brep* b = ON_Brep::Cast(g);
    std::unique_ptr<ON_Brep> form;
    if (b == nullptr)
    {
        form.reset(g->BrepForm(nullptr));
        b = form.get();
    }
    if (b == nullptr)
        return false;
    py::dict d;
    d["lazy"] = true;
    d["on_bytes"] = object_bytes(*g);
    d["saved_mesh"] = mesh;
    d["face_count"] = b->m_F.Count();
    d["edge_count"] = b->m_E.Count();
    d["solid"] = b->IsSolid();
    d["natural"] = b->m_F.Count() == 1 && b->FaceIsSurface(0);      // a surface: one untrimmed face
    d["edge_lines"] = edge_lines(*b);
    d["nets"] = face_nets(*b);
    o["kind"] = "brep";
    o["geometry"] = d;
    return true;
}

// kind + geometry dict of a model object; ("other", class name) when not read. lazy: breps and extrusions
// with a saved mesh as lazy_entry gives them.
void geometry_entry(const ON_Geometry* g, py::dict& o, bool lazy = false)
{
    o["class"] = std::string(g->ClassId()->ClassName());
    if (lazy && lazy_entry(g, o))
        return;
    if (const ON_Brep* b = ON_Brep::Cast(g))
    {
        o["kind"] = "brep";
        py::dict d = brep_dict(*b);
        d["saved_mesh"] = saved_mesh(g);
        o["geometry"] = d;
        return;
    }
    if (const ON_Extrusion* x = ON_Extrusion::Cast(g))
    {
        ON_Brep* b = x->BrepForm(nullptr);
        if (b != nullptr)
        {
            o["kind"] = "brep";
            py::dict d = brep_dict(*b);
            d["saved_mesh"] = saved_mesh(g);
            o["geometry"] = d;
            delete b;
            return;
        }
    }
    if (const ON_SubD* s = ON_SubD::Cast(g))
    {
        o["kind"] = "subd";
        o["geometry"] = subd_dict(*s);
        return;
    }
    if (const ON_Surface* s = ON_Surface::Cast(g))
    {
        ON_Brep* b = s->BrepForm(nullptr);
        if (b != nullptr)
        {
            o["kind"] = "brep";
            o["geometry"] = brep_dict(*b);
            delete b;
            return;
        }
    }
    if (const ON_Curve* c = ON_Curve::Cast(g))
    {
        py::object cd = nurbs_curve(*c, true);
        if (!cd.is_none())
        {
            o["kind"] = "curve";
            o["geometry"] = cd;
            return;
        }
    }
    if (const ON_Mesh* m = ON_Mesh::Cast(g))
    {
        o["kind"] = "mesh";
        o["geometry"] = mesh_dict(*m);
        return;
    }
    if (const ON_Point* p = ON_Point::Cast(g))
    {
        o["kind"] = "points";                    // (n, 3) float64
        o["geometry"] = points_array(1, [&](int) { return p->point; });
        return;
    }
    if (const ON_PointCloud* pc = ON_PointCloud::Cast(g))
    {
        o["kind"] = "points";
        o["geometry"] = points_array(pc->m_P.Count(), [&](int i) { return pc->m_P[i]; });
        return;
    }
    if (const ON_InstanceRef* r = ON_InstanceRef::Cast(g))
    {
        o["kind"] = "instance";
        py::dict d;
        d["definition"] = id_str(r->m_instance_definition_uuid);
        d["xform"] = xform_rows(r->m_xform);
        o["geometry"] = d;
        return;
    }
    o["kind"] = "other";
    o["geometry"] = py::none();
}

// ---------------------------------------------------------------------------
// Materials, textures, files inside the .3dm, texture mappings, lights and named views
// ---------------------------------------------------------------------------

py::tuple point_tuple(const ON_3dPoint& p)
{
    return py::make_tuple(p.x, p.y, p.z);
}

py::tuple vector_tuple(const ON_3dVector& v)
{
    return py::make_tuple(v.x, v.y, v.z);
}

py::tuple color4f(const ON_4fColor& c)
{
    return py::make_tuple(c.Red(), c.Green(), c.Blue(), c.Alpha());
}

// {"type": ON_Texture::TYPE, "on", "path" (as Rhino saved it), "relative", "channel" (mapping channel),
//  "uvw": 4 x 4 rows, "amount" (blend constant), "mode", "bump": (lo, hi), "linear", "clamp"}
py::dict texture_dict(const ON_Texture& t)
{
    py::dict d;
    d["type"] = (int)t.m_type;
    d["on"] = t.m_bOn;
    d["path"] = utf8(t.m_image_file_reference.FullPath());
    d["relative"] = utf8(t.m_image_file_reference.RelativePath());
    d["channel"] = (int)t.m_mapping_channel_id;
    d["uvw"] = xform_rows(t.m_uvw);
    d["amount"] = t.m_blend_constant_A;
    d["mode"] = (int)t.m_mode;
    d["bump"] = py::make_tuple(t.m_bump_scale[0], t.m_bump_scale[1]);
    d["linear"] = t.m_bTreatAsLinear;
    d["clamp"] = t.m_wrapu == ON_Texture::WRAP::clamp_wrap;
    return d;
}

// A material as Rhino keeps its simple form (what Rhino's own viewport shows, for every render engine), its
// physically based form when it has one, its textures, and its material channels ({channel: material
// index}: the materials single faces of a polysurface use).
py::dict material_dict(const ON_Material& m, const ONX_Model& model)
{
    py::dict d;
    d["index"] = m.Index();
    d["id"] = id_str(m.Id());
    d["name"] = utf8(m.Name());
    d["color"] = color_tuple(m.Diffuse());
    d["ambient"] = color_tuple(m.Ambient());
    d["emission"] = color_tuple(m.Emission());
    d["specular"] = color_tuple(m.Specular());
    d["reflection"] = color_tuple(m.m_reflection);
    d["transparent"] = color_tuple(m.m_transparent);
    d["transparency"] = m.Transparency();
    d["reflectivity"] = m.Reflectivity();
    d["shine"] = m.Shine() / ON_Material::MaxShine;
    d["ior"] = m.m_index_of_refraction;
    d["fresnel"] = m.FresnelReflections();
    d["reflection_glossiness"] = m.m_reflection_glossiness;
    d["refraction_glossiness"] = m.m_refraction_glossiness;
    d["unlit"] = m.DisableLighting();
    if (m.IsPhysicallyBased())
    {
        const std::shared_ptr<ON_PhysicallyBasedMaterial> p = m.PhysicallyBased();
        if (p)
        {
            py::dict q;
            q["base_color"] = color4f(p->BaseColor());
            q["metallic"] = p->Metallic();
            q["roughness"] = p->Roughness();
            q["specular"] = p->Specular();
            q["opacity"] = p->Opacity();
            q["opacity_ior"] = p->OpacityIOR();
            q["opacity_roughness"] = p->OpacityRoughness();
            q["emission"] = color4f(p->Emission());
            q["clearcoat"] = p->Clearcoat();
            q["clearcoat_roughness"] = p->ClearcoatRoughness();
            q["sheen"] = p->Sheen();
            q["subsurface"] = p->Subsurface();
            q["anisotropic"] = p->Anisotropic();
            q["alpha"] = p->Alpha();
            d["pbr"] = q;
        }
    }
    py::list tex;
    for (int i = 0; i < m.m_textures.Count(); ++i)
        tex.append(texture_dict(m.m_textures[i]));
    d["textures"] = tex;
    py::dict ch;
    for (int i = 0; i < m.m_material_channel.Count(); ++i)
    {
        const ON_UuidIndex& ui = m.m_material_channel[i];
        const ON_ModelComponentReference r = model.MaterialFromId(ui.m_id);
        if (const ON_Material* cm = ON_Material::Cast(r.ModelComponent()))
            ch[py::int_(ui.m_i)] = cm->Index();
    }
    d["channels"] = ch;
    return d;
}

// The texture whose coordinates the import computes for an object: the material's colour texture, else its
// first texture that is on.
const ON_Texture* main_texture(const ON_Material& m)
{
    const ON_Texture* best = nullptr;
    for (int i = 0; i < m.m_textures.Count(); ++i)
    {
        const ON_Texture& t = m.m_textures[i];
        if (!t.m_bOn || t.m_image_file_reference.FullPath().IsEmpty())
            continue;
        if (t.m_type == ON_Texture::TYPE::bitmap_texture)
            return &t;
        if (best == nullptr)
            best = &t;
    }
    return best;
}

// The object's texture mapping channels (Rhino keeps them per render plug-in: the first set that has any).
const ON_MappingRef* mapping_ref_of(const ON_3dmObjectAttributes& a)
{
    const ON_ClassArray<ON_MappingRef>& refs = a.m_rendering_attributes.m_mappings;
    for (int i = 0; i < refs.Count(); ++i)
        if (refs[i].m_mapping_channels.Count() > 0)
            return &refs[i];
    return nullptr;
}

// Texture coordinates (u, v per vertex, appended to out) of a mesh, as Rhino computes them for this texture
// of this material: through the object's mapping on the texture's channel (planar, box, cylinder, sphere...),
// or from the surface parameters by default. Falls back to the mesh's own; false when it has none.
bool mesh_tcs(const ON_Mesh& m, const ONX_Model& model, const ON_Material& mat, const ON_Texture& tex,
              const ON_MappingRef* ref, std::vector<float>& out)
{
    const int n = m.VertexCount();
    const ON_TextureCoordinates* tc = nullptr;
    if (m.SetCachedTextureCoordinatesFromMaterial(model, mat, ref))
        tc = m.GetCachedTextureCoordinates(model, tex, ref);
    if (tc != nullptr && tc->m_T.Count() == n)
    {
        for (int i = 0; i < n; ++i)
        {
            out.push_back(tc->m_T[i].x);
            out.push_back(tc->m_T[i].y);
        }
        return true;
    }
    if (m.m_T.Count() == n)
    {
        for (int i = 0; i < n; ++i)
        {
            out.push_back((float)m.m_T[i].x);
            out.push_back((float)m.m_T[i].y);
        }
        return true;
    }
    return false;
}

py::array_t<float> uv_array(const std::vector<float>& uv)
{
    py::array_t<float> a({(py::ssize_t)(uv.size() / 2), (py::ssize_t)2});
    std::copy(uv.begin(), uv.end(), a.mutable_data());
    return a;
}

// The custom mapping (planar, box, cylinder, sphere...) a texture uses on an object, for texture coordinates
// of meshes made later (a body built when a tool needs it): {"type", "bytes", "xform" (the object's moves
// since the mapping was set)}; None for the default surface mapping.
py::object custom_mapping(const ONX_Model& model, const ON_Texture& tex, const ON_MappingRef* ref)
{
    if (ref == nullptr)
        return py::none();
    const ON_MappingChannel* mc = ref->MappingChannel(tex.m_mapping_channel_id);
    if (mc == nullptr)
        return py::none();
    const ON_ModelComponentReference r =
        model.ComponentFromId(ON_ModelComponent::Type::TextureMapping, mc->m_mapping_id);
    const ON_TextureMapping* tm = ON_TextureMapping::Cast(r.ModelComponent());
    if (tm == nullptr || tm->m_type == ON_TextureMapping::TYPE::srfp_mapping ||
        tm->m_type == ON_TextureMapping::TYPE::no_mapping)
        return py::none();
    py::dict d;
    d["type"] = (int)tm->m_type;
    d["bytes"] = object_bytes(*tm);
    d["xform"] = xform_rows(mc->m_object_xform.IsZero() ? ON_Xform::IdentityTransformation : mc->m_object_xform);
    d["plugin"] = id_str(ref->m_plugin_id);
    d["channel"] = (int)tex.m_mapping_channel_id;
    return d;
}

// Per face of a brep: a point inside it (where the import finds the face again once the body is built), the
// part of the texture square Rhino gave it ("pack": (u0, u1, v0, v1, rotated), from its saved mesh; the
// whole square without one), whether it is reversed ("rev") and its material channel.
py::list face_info(const ON_Brep& b)
{
    py::list out;
    for (int fi = 0; fi < b.m_F.Count(); ++fi)
    {
        const ON_BrepFace& f = b.m_F[fi];
        const ON_Mesh* m = f.Mesh(ON::render_mesh);
        py::dict d;
        d["channel"] = f.MaterialChannelIndex();
        d["rev"] = f.m_bRev;          // the import's face runs its surface's u the other way then
        ON_3dPoint anchor = ON_3dPoint::UnsetPoint;
        py::object pack = py::make_tuple(0.0, 1.0, 0.0, 1.0, false);
        if (m != nullptr && m->FaceCount() > 0)
        {
            const ON_MeshFace& q = m->m_F[m->FaceCount() / 2];
            const int k = q.IsTriangle() ? 3 : 4;
            if (m->m_S.Count() == m->VertexCount())
            {
                double s = 0.0, t = 0.0;
                for (int j = 0; j < k; ++j)
                {
                    s += m->m_S[q.vi[j]].x;
                    t += m->m_S[q.vi[j]].y;
                }
                anchor = f.PointAt(s / k, t / k);
            }
            else
            {
                ON_3dPoint c(0.0, 0.0, 0.0);
                for (int j = 0; j < k; ++j)
                    c += ON_3dPoint(m->Vertex(q.vi[j]));
                anchor = c / k;
            }
            if (m->HasPackedTextureRegion())
                pack = py::make_tuple(m->m_packed_tex_domain[0][0], m->m_packed_tex_domain[0][1],
                                      m->m_packed_tex_domain[1][0], m->m_packed_tex_domain[1][1],
                                      m->m_packed_tex_rotate);
        }
        if (!anchor.IsValid())
            anchor = f.PointAt(f.Domain(0).Mid(), f.Domain(1).Mid());
        d["anchor"] = point_tuple(anchor);
        d["pack"] = pack;
        out.append(d);
    }
    return out;
}

// Rhino's lights: [{"name", "id", "style" (ON::light_style), "location", "direction", "length", "width",
// "color", "intensity", "watts", "spot_angle" (radians, half the cone), "hot_spot", "spot_exponent",
// "shadow", "enabled", "layer", "visible"}]
py::list read_lights(const ONX_Model& model)
{
    py::list out;
    ONX_ModelComponentIterator it(model, ON_ModelComponent::Type::RenderLight);
    for (const ON_ModelComponent* c = it.FirstComponent(); c != nullptr; c = it.NextComponent())
    {
        const ON_ModelGeometryComponent* mg = ON_ModelGeometryComponent::Cast(c);
        const ON_Light* L = mg ? ON_Light::Cast(mg->Geometry(nullptr)) : nullptr;
        if (L == nullptr)
            continue;
        const ON_3dmObjectAttributes* a = mg->Attributes(nullptr);
        py::dict d;
        d["name"] = utf8(a != nullptr && !a->m_name.IsEmpty() ? a->m_name : L->LightName());
        d["id"] = id_str(a != nullptr ? a->m_uuid : L->m_light_id);
        d["style"] = (int)L->Style();
        d["location"] = point_tuple(L->Location());
        d["direction"] = vector_tuple(L->Direction());
        d["length"] = vector_tuple(L->Length());
        d["width"] = vector_tuple(L->Width());
        d["color"] = color_tuple(L->Diffuse());
        d["intensity"] = L->Intensity();
        d["watts"] = L->PowerWatts();
        d["spot_angle"] = L->SpotAngleRadians();
        d["hot_spot"] = L->HotSpot();
        d["spot_exponent"] = L->SpotExponent();
        d["shadow"] = L->ShadowIntensity();
        d["enabled"] = L->IsEnabled();
        d["layer"] = a != nullptr ? a->m_layer_index : -1;
        d["visible"] = a == nullptr || (a->IsVisible() && a->Mode() != ON::hidden_object);
        out.append(d);
    }
    return out;
}

// Rhino's named views: [{"name", "projection" ("perspective", "parallel", "two_point"), "location", "x", "y",
// "z" (the camera's frame: z points back from the view), "frustum": (left, right, bottom, top, near, far),
// "target", "lens" (Rhino's 35 mm lens length)}]
py::list read_views(const ONX_Model& model)
{
    py::list out;
    const ON_ClassArray<ON_3dmView>& views = model.m_settings.m_named_views;
    for (int i = 0; i < views.Count(); ++i)
    {
        const ON_3dmView& v = views[i];
        const ON_Viewport& vp = v.m_vp;
        double l, r, b, t, n, f;
        if (!vp.GetFrustum(&l, &r, &b, &t, &n, &f))
            continue;
        py::dict d;
        d["name"] = utf8(v.m_name);
        d["projection"] = vp.IsTwoPointPerspectiveProjection() ? "two_point"
                          : vp.IsPerspectiveProjection()       ? "perspective"
                                                               : "parallel";
        d["location"] = point_tuple(vp.CameraLocation());
        d["x"] = vector_tuple(vp.CameraX());
        d["y"] = vector_tuple(vp.CameraY());
        d["z"] = vector_tuple(vp.CameraZ());
        d["frustum"] = py::make_tuple(l, r, b, t, n, f);
        d["target"] = point_tuple(vp.TargetPoint());
        double lens = 0.0;
        vp.GetCamera35mmLensLength(&lens);
        d["lens"] = lens;
        out.append(d);
    }
    return out;
}

std::wstring lower_name(const ON_wString& path)
{
    std::wstring s(static_cast<const wchar_t*>(path));
    const size_t cut = s.find_last_of(L"/\\");
    if (cut != std::wstring::npos)
        s = s.substr(cut + 1);
    std::transform(s.begin(), s.end(), s.begin(), [](wchar_t c) { return (wchar_t)towlower(c); });
    return s;
}

// The files inside the .3dm (Rhino 7 and later keep the textures there) whose file names are in `wanted`
// (lower case): {path as Rhino saved it: bytes}.
py::dict embedded_files(const ONX_Model& model, const std::set<std::wstring>& wanted)
{
    py::dict out;
    ONX_ModelComponentIterator it(model, ON_ModelComponent::Type::EmbeddedFile);
    for (const ON_ModelComponent* c = it.FirstComponent(); c != nullptr; c = it.NextComponent())
    {
        const ON_EmbeddedFile* ef = ON_EmbeddedFile::Cast(c);
        if (ef == nullptr || wanted.find(lower_name(ef->Filename())) == wanted.end())
            continue;
        ON_Buffer buf;
        if (!ef->SaveToBuffer(buf))
            continue;
        std::string bytes((size_t)buf.Size(), '\0');
        buf.SeekFromStart(0);
        if (buf.Read(bytes.size(), bytes.data()) != bytes.size())
            continue;
        out[py::str(utf8(ef->Filename()))] = py::bytes(bytes);
    }
    return out;
}

// What an object's material needs from its geometry: the material of each brep face whose material
// channel names another ("face_materials": material index per face, -1 for the object's own), and, when the
// material has a texture, the texture coordinates of its saved mesh (or mesh) as Rhino computes them
// ("uvs"), its custom mapping ("mapping") and its faces' anchors and texture squares ("face_info").
void material_extras(const ONX_Model& model, const ON_Material& mat, const ON_3dmObjectAttributes& a,
                     const ON_Geometry* g, py::dict& o)
{
    if (!o.contains("kind") || !o.contains("geometry"))
        return;
    const std::string kind = o["kind"].cast<std::string>();
    py::object go = o["geometry"];
    if ((kind != "brep" && kind != "mesh") || !py::isinstance<py::dict>(go))
        return;
    py::dict gd = go.cast<py::dict>();
    const ON_Brep* b = ON_Brep::Cast(g);
    bool faces_needed = false;
    if (b != nullptr)
    {
        py::list fm;
        bool any = false;
        for (int fi = 0; fi < b->m_F.Count(); ++fi)
        {
            const int ch = b->m_F[fi].MaterialChannelIndex();
            int mi = -1;
            if (ch > 0)
            {
                const ON_ModelComponentReference r = model.MaterialFromId(mat.MaterialChannelIdFromIndex(ch));
                const ON_Material* fmat = ON_Material::Cast(r.ModelComponent());
                if (fmat != nullptr && fmat->Index() >= 0 && fmat->Index() != mat.Index())
                    mi = fmat->Index();
            }
            any = any || mi >= 0;
            fm.append(mi);
        }
        if (any)
        {
            o["face_materials"] = fm;
            faces_needed = true;
        }
    }
    const ON_Texture* tex = main_texture(mat);
    if (tex != nullptr)
    {
        const ON_MappingRef* ref = mapping_ref_of(a);
        std::vector<float> uv;
        if (const ON_Mesh* m = ON_Mesh::Cast(g))
        {
            if (mesh_tcs(*m, model, mat, *tex, ref, uv))
                gd["uvs"] = uv_array(uv);
        }
        else
        {
            std::vector<const ON_Mesh*> parts;
            if (gd.contains("saved_mesh") && !gd["saved_mesh"].is_none() && saved_parts(g, parts))
            {
                bool ok = true;
                for (const ON_Mesh* pm : parts)
                    ok = ok && mesh_tcs(*pm, model, mat, *tex, ref, uv);
                if (ok)
                {
                    py::dict sm = gd["saved_mesh"].cast<py::dict>();
                    sm["uvs"] = uv_array(uv);
                }
            }
            o["mapping"] = custom_mapping(model, *tex, ref);
            faces_needed = faces_needed || b != nullptr;
        }
    }
    if (faces_needed && b != nullptr)
        gd["face_info"] = face_info(*b);
}

struct UuidLess
{
    bool operator()(const ON_UUID& a, const ON_UUID& b) const { return ON_UuidCompare(a, b) < 0; }
};

// The box of each block definition, in definition space (nested blocks to a depth of 8), worked out once
// per definition: a particle export places one definition hundreds of thousands of times.
struct DefinitionBoxes
{
    const ONX_Model& model;
    std::map<ON_UUID, ON_BoundingBox, UuidLess> boxes;

    explicit DefinitionBoxes(const ONX_Model& m) : model(m) {}

    ON_BoundingBox get(const ON_UUID& def_id, int depth = 0)
    {
        auto it = boxes.find(def_id);
        if (it != boxes.end())
            return it->second;
        ON_BoundingBox box;
        if (depth <= 8)
        {
            const ON_ModelComponentReference r =
                model.ComponentFromId(ON_ModelComponent::Type::InstanceDefinition, def_id);
            if (const ON_InstanceDefinition* idef = ON_InstanceDefinition::Cast(r.ModelComponent()))
            {
                const ON_SimpleArray<ON_UUID>& ids = idef->InstanceGeometryIdList();
                for (int k = 0; k < ids.Count(); ++k)
                {
                    const ON_ModelComponentReference gr =
                        model.ComponentFromId(ON_ModelComponent::Type::ModelGeometry, ids[k]);
                    const ON_ModelGeometryComponent* mg = ON_ModelGeometryComponent::Cast(gr.ModelComponent());
                    const ON_Geometry* g = mg ? mg->Geometry(nullptr) : nullptr;
                    if (g == nullptr)
                        continue;
                    if (const ON_InstanceRef* ir = ON_InstanceRef::Cast(g))
                        box.Union(placed(*ir, depth + 1));
                    else
                        box.Union(g->BoundingBox());
                }
            }
        }
        boxes[def_id] = box;
        return box;
    }

    ON_BoundingBox placed(const ON_InstanceRef& ir, int depth = 0)
    {
        ON_BoundingBox b = get(ir.m_instance_definition_uuid, depth);
        if (b.IsValid())
            b.Transform(ir.m_xform);
        return b;
    }
};

// Whether read_3dm reads an object's geometry (the rest is counted as skipped).
bool is_known(const ON_Geometry* g)
{
    return ON_Brep::Cast(g) || ON_Extrusion::Cast(g) || ON_SubD::Cast(g) || ON_Surface::Cast(g) ||
           ON_Curve::Cast(g) || ON_Mesh::Cast(g) || ON_Point::Cast(g) || ON_PointCloud::Cast(g) ||
           ON_InstanceRef::Cast(g);
}

// One read of a file for both calls the import makes: peek_3dm (the import options' summary) keeps the
// model it read, and a read_3dm of the same unchanged file takes it instead of reading the file again.
// Only the last file is kept (forget_3dm frees it).
struct FileKey
{
    std::string path;
    long long mtime = 0;
    unsigned long long size = 0;
    bool operator==(const FileKey& o) const { return path == o.path && mtime == o.mtime && size == o.size; }
};

FileKey file_key(const std::string& path)
{
    FileKey k;
    k.path = path;
    std::error_code ec;
    const std::filesystem::path p = std::filesystem::u8path(path);
    k.size = (unsigned long long)std::filesystem::file_size(p, ec);
    if (!ec)
        k.mtime = (long long)std::filesystem::last_write_time(p, ec).time_since_epoch().count();
    return k;
}

FileKey g_kept_key;
ONX_Model* g_kept = nullptr;    // not a static object: freed by forget_3dm, never at exit (openNURBS's own
                                // statics may be gone by then)

void forget_3dm()
{
    delete g_kept;
    g_kept = nullptr;
    g_kept_key = FileKey();
}

// The model of a file: the kept one when it is this file, unchanged; else read now.
std::unique_ptr<ONX_Model> load_model(const std::string& path, FileKey& key)
{
    key = file_key(path);
    if (g_kept != nullptr && g_kept_key == key)
    {
        std::unique_ptr<ONX_Model> m(g_kept);
        g_kept = nullptr;
        g_kept_key = FileKey();
        return m;
    }
    forget_3dm();
    auto m = std::make_unique<ONX_Model>();
    ON_wString log_text;
    ON_TextLog log(log_text);
    bool ok;
    {
        py::gil_scoped_release nogil;
        ok = m->Read(path.c_str(), &log);
    }
    if (!ok)
        throw std::runtime_error("could not read the .3dm file: " + text_of(log_text));
    return m;
}

void keep_model(std::unique_ptr<ONX_Model> m, const FileKey& key)
{
    forget_3dm();
    g_kept = m.release();
    g_kept_key = key;
}

py::object box_tuple(const ON_BoundingBox& box)
{
    if (!box.IsValid())
        return py::none();
    return py::make_tuple(py::make_tuple(box.m_min.x, box.m_min.y, box.m_min.z),
                          py::make_tuple(box.m_max.x, box.m_max.y, box.m_max.z));
}

// Plain block instances (no name, no user strings, shown), grouped by layer, block, colour and material:
// one (N, 4, 4) array of transforms per group instead of one dict per instance.
struct GroupKey
{
    int layer;
    ON_UUID def;
    long long color;     // ON_Color value when the colour is the object's own, else -1
    int material;        // material index when it is the object's own, else -1
    bool operator<(const GroupKey& o) const
    {
        if (layer != o.layer)
            return layer < o.layer;
        const int c = ON_UuidCompare(def, o.def);
        if (c != 0)
            return c < 0;
        if (color != o.color)
            return color < o.color;
        return material < o.material;
    }
};

py::dict read_3dm(const std::string& path, bool group_instances, bool lazy_breps)
{
    FileKey key;
    std::unique_ptr<ONX_Model> owned = load_model(path, key);
    ONX_Model& model = *owned;

    py::dict out;
    const ON_3dmUnitsAndTolerances& ut = model.m_settings.m_ModelUnitsAndTolerances;
    py::dict settings;
    settings["unit_system"] = (int)ut.m_unit_system.UnitSystem();
    settings["meters_per_unit"] = ut.m_unit_system.MetersPerUnit(ON_DBL_QNAN);
    settings["tolerance"] = ut.m_absolute_tolerance;
    settings["angle_tolerance"] = ut.m_angle_tolerance;
    settings["archive_version"] = model.m_3dm_file_version;
    out["settings"] = settings;

    py::list layers;
    {
        ONX_ModelComponentIterator it(model, ON_ModelComponent::Type::Layer);
        for (const ON_ModelComponent* c = it.FirstComponent(); c != nullptr; c = it.NextComponent())
        {
            const ON_Layer* l = ON_Layer::Cast(c);
            if (l == nullptr)
                continue;
            py::dict d;
            d["index"] = l->Index();
            d["id"] = id_str(l->Id());
            d["name"] = utf8(l->Name());
            d["parent"] = ON_UuidIsNil(l->ParentLayerId()) ? std::string() : id_str(l->ParentLayerId());
            d["color"] = color_tuple(l->Color());
            d["visible"] = l->IsVisible();
            d["locked"] = l->IsLocked();
            d["material"] = l->RenderMaterialIndex();
            layers.append(d);
        }
    }
    out["layers"] = layers;

    py::list materials;
    std::set<std::wstring> texture_names;           // (lower case) for the files inside the .3dm
    {
        ONX_ModelComponentIterator it(model, ON_ModelComponent::Type::RenderMaterial);
        for (const ON_ModelComponent* c = it.FirstComponent(); c != nullptr; c = it.NextComponent())
        {
            const ON_Material* m = ON_Material::Cast(c);
            if (m == nullptr)
                continue;
            materials.append(material_dict(*m, model));
            for (int i = 0; i < m->m_textures.Count(); ++i)
                if (!m->m_textures[i].m_image_file_reference.FullPath().IsEmpty())
                    texture_names.insert(lower_name(m->m_textures[i].m_image_file_reference.FullPath()));
        }
    }
    out["materials"] = materials;
    out["files"] = embedded_files(model, texture_names);
    out["lights"] = read_lights(model);
    out["views"] = read_views(model);

    py::list idefs;
    {
        ONX_ModelComponentIterator it(model, ON_ModelComponent::Type::InstanceDefinition);
        for (const ON_ModelComponent* c = it.FirstComponent(); c != nullptr; c = it.NextComponent())
        {
            const ON_InstanceDefinition* idef = ON_InstanceDefinition::Cast(c);
            if (idef == nullptr)
                continue;
            py::dict d;
            d["id"] = id_str(idef->Id());
            d["name"] = utf8(idef->Name());
            py::list ids;
            const ON_SimpleArray<ON_UUID>& gl = idef->InstanceGeometryIdList();
            for (int k = 0; k < gl.Count(); ++k)
                ids.append(id_str(gl[k]));
            d["objects"] = ids;
            idefs.append(d);
        }
    }
    out["definitions"] = idefs;

    py::list objects;
    DefinitionBoxes boxes(model);
    ON_BoundingBox box;                                  // the visible model's (block instances placed)
    struct Group
    {
        py::object color;
        std::vector<double> xf;                          // 16 per instance, row by row
    };
    std::map<GroupKey, Group> groups;
    {
        ONX_ModelComponentIterator it(model, ON_ModelComponent::Type::ModelGeometry);
        for (const ON_ModelComponent* c = it.FirstComponent(); c != nullptr; c = it.NextComponent())
        {
            const ON_ModelGeometryComponent* mg = ON_ModelGeometryComponent::Cast(c);
            if (mg == nullptr)
                continue;
            const ON_Geometry* g = mg->Geometry(nullptr);
            const ON_3dmObjectAttributes* a = mg->Attributes(nullptr);
            if (g == nullptr)
                continue;
            const ON_InstanceRef* ir = ON_InstanceRef::Cast(g);
            const bool idef_object = a != nullptr && a->IsInstanceDefinitionObject();
            if (!idef_object && ir != nullptr)
                box.Union(boxes.placed(*ir));
            else if (!idef_object && is_known(g))
                box.Union(g->BoundingBox());
            if (group_instances && ir != nullptr && a != nullptr && !idef_object && a->IsVisible() &&
                a->Mode() != ON::hidden_object && a->m_name.IsEmpty() && a->UserStringCount() == 0)
            {
                const bool own_color = a->ColorSource() == ON::color_from_object;
                const GroupKey gk{a->m_layer_index, ir->m_instance_definition_uuid,
                                  own_color ? (long long)(unsigned int)a->m_color : -1LL,
                                  a->MaterialSource() == ON::material_from_object ? a->m_material_index : -1};
                Group& grp = groups[gk];
                if (grp.xf.empty())
                    grp.color = own_color ? py::object(color_tuple(a->m_color)) : py::object(py::none());
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        grp.xf.push_back(ir->m_xform.m_xform[i][j]);
                continue;
            }
            py::dict o;
            geometry_entry(g, o, lazy_breps);
            if (a != nullptr)
            {
                o["id"] = id_str(a->m_uuid);
                o["name"] = utf8(a->m_name);
                o["layer"] = a->m_layer_index;
                o["color"] = a->ColorSource() == ON::color_from_object ? py::object(color_tuple(a->m_color))
                                                                         : py::object(py::none());
                // the material Rhino renders it with: its own, its layer's (or its block instance's, which the
                // import cannot tell apart per instance: its own or its layer's then); -1 for the default
                const ON_ModelComponentReference mr = model.MaterialFromAttributes(*a);
                const ON_Material* mat = ON_Material::Cast(mr.ModelComponent());
                o["material"] = mat != nullptr ? mat->Index() : -1;
                o["material_source"] = (int)a->MaterialSource();
                if (mat != nullptr && mat->Index() >= 0)
                    material_extras(model, *mat, *a, g, o);
                o["visible"] = a->IsVisible() && a->Mode() != ON::hidden_object;
                o["locked"] = a->Mode() == ON::locked_object;
                o["definition_object"] = a->IsInstanceDefinitionObject();
                ON_ClassArray<ON_UserString> us;
                a->GetUserStrings(us);
                py::dict uds;
                for (int k = 0; k < us.Count(); ++k)
                    uds[py::str(utf8(us[k].m_key))] = utf8(us[k].m_string_value);
                o["user_strings"] = uds;
            }
            objects.append(o);
        }
    }
    out["objects"] = objects;
    // [{"layer", "definition", "color", "material", "xforms": (N, 4, 4) float64}] (empty unless group_instances)
    py::list instance_groups;
    for (auto& kv : groups)
    {
        const py::ssize_t n = (py::ssize_t)(kv.second.xf.size() / 16);
        py::array_t<double> xf({n, (py::ssize_t)4, (py::ssize_t)4});
        std::copy(kv.second.xf.begin(), kv.second.xf.end(), xf.mutable_data());
        py::dict d;
        d["layer"] = kv.first.layer;
        d["definition"] = id_str(kv.first.def);
        d["color"] = kv.second.color;
        d["material"] = kv.first.material;
        d["xforms"] = xf;
        instance_groups.append(d);
    }
    out["instance_groups"] = instance_groups;
    out["bbox"] = box_tuple(box);
    return out;
}

// ---------------------------------------------------------------------------
// dict -> openNURBS geometry
// ---------------------------------------------------------------------------

std::vector<double> dvec(py::handle h)
{
    return h.cast<std::vector<double>>();
}

// Points as an (n, 3) numpy array (fast) or a sequence of (x, y, z).
std::vector<ON_3dPoint> points_in(py::handle h)
{
    std::vector<ON_3dPoint> out;
    if (py::isinstance<py::array>(h))
    {
        auto a = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(h);
        if (!a || a.ndim() != 2 || a.shape(1) != 3)
            throw std::invalid_argument("points: an (n, 3) array is needed");
        auto r = a.unchecked<2>();
        out.reserve((size_t)a.shape(0));
        for (py::ssize_t i = 0; i < a.shape(0); ++i)
            out.emplace_back(r(i, 0), r(i, 1), r(i, 2));
        return out;
    }
    for (const auto& p : h.cast<std::vector<std::vector<double>>>())
        out.emplace_back(p.at(0), p.at(1), p.at(2));
    return out;
}

// Mesh faces as an (m, 3) or (m, 4) int array (a 4th index < 0: a triangle) or a sequence of 3 or 4 indices.
std::vector<std::vector<int>> faces_in(py::handle h)
{
    if (py::isinstance<py::array>(h))
    {
        auto a = py::array_t<int, py::array::c_style | py::array::forcecast>::ensure(h);
        if (!a || a.ndim() != 2 || (a.shape(1) != 3 && a.shape(1) != 4))
            throw std::invalid_argument("faces: an (m, 3) or (m, 4) array is needed");
        auto r = a.unchecked<2>();
        std::vector<std::vector<int>> out((size_t)a.shape(0));
        for (py::ssize_t i = 0; i < a.shape(0); ++i)
        {
            const bool quad = a.shape(1) == 4 && r(i, 3) >= 0;
            out[(size_t)i] = quad ? std::vector<int>{r(i, 0), r(i, 1), r(i, 2), r(i, 3)}
                                  : std::vector<int>{r(i, 0), r(i, 1), r(i, 2)};
        }
        return out;
    }
    return h.cast<std::vector<std::vector<int>>>();
}

// Transforms as an (n, 4, 4) or (n, 16) array, row by row.
py::array_t<double, py::array::c_style | py::array::forcecast> xforms_in(py::handle h)
{
    auto a = py::array_t<double, py::array::c_style | py::array::forcecast>::ensure(h);
    if (!a || !((a.ndim() == 3 && a.shape(1) == 4 && a.shape(2) == 4) || (a.ndim() == 2 && a.shape(1) == 16)))
        throw std::invalid_argument("xforms: an (n, 4, 4) array is needed");
    return a;
}

ON_NurbsCurve* make_curve(py::handle hd, int dim)
{
    py::dict d = hd.cast<py::dict>();
    const int degree = d["degree"].cast<int>();
    auto pts = d["points"].cast<std::vector<std::vector<double>>>();
    std::vector<double> w = d.contains("weights") && !d["weights"].is_none() ? dvec(d["weights"]) : std::vector<double>();
    std::vector<double> U = dvec(d["knots"]);
    const int n = (int)pts.size();
    const bool rational = !w.empty();
    if (n < degree + 1 || (int)U.size() != n + degree + 1 || (rational && (int)w.size() != n))
        throw std::invalid_argument("curve: points, degree and knots do not fit");
    auto* c = new ON_NurbsCurve(dim, rational, degree + 1, n);
    for (int i = 0; i < n; ++i)
    {
        const double x = pts[i][0], y = pts[i][1], z = pts[i].size() > 2 ? pts[i][2] : 0.0;
        if (rational)
            c->SetCV(i, ON_4dPoint(x * w[i], y * w[i], z * w[i], w[i]));
        else
            c->SetCV(i, ON_3dPoint(x, y, z));
    }
    for (int k = 0; k < c->KnotCount(); ++k)
        c->SetKnot(k, U[k + 1]);
    return c;
}

ON_NurbsSurface* make_surface(py::handle hd)
{
    py::dict d = hd.cast<py::dict>();
    const int du = d["degree_u"].cast<int>(), dv = d["degree_v"].cast<int>();
    const int nu = d["count_u"].cast<int>(), nv = d["count_v"].cast<int>();
    auto pts = d["points"].cast<std::vector<std::vector<double>>>();
    std::vector<double> w = d.contains("weights") && !d["weights"].is_none() ? dvec(d["weights"]) : std::vector<double>();
    std::vector<double> Uu = dvec(d["knots_u"]), Uv = dvec(d["knots_v"]);
    const bool rational = !w.empty();
    if ((int)pts.size() != nu * nv || (int)Uu.size() != nu + du + 1 || (int)Uv.size() != nv + dv + 1 ||
        (rational && (int)w.size() != nu * nv))
        throw std::invalid_argument("surface: points, degrees and knots do not fit");
    auto* s = new ON_NurbsSurface(3, rational, du + 1, dv + 1, nu, nv);
    for (int i = 0; i < nu; ++i)
        for (int j = 0; j < nv; ++j)
        {
            const auto& p = pts[i * nv + j];
            if (rational)
            {
                const double ww = w[i * nv + j];
                s->SetCV(i, j, ON_4dPoint(p[0] * ww, p[1] * ww, p[2] * ww, ww));
            }
            else
                s->SetCV(i, j, ON_3dPoint(p[0], p[1], p[2]));
        }
    for (int k = 0; k < s->KnotCount(0); ++k)
        s->SetKnot(0, k, Uu[k + 1]);
    for (int k = 0; k < s->KnotCount(1); ++k)
        s->SetKnot(1, k, Uv[k + 1]);
    return s;
}

// A brep from explicit topology:
//   "surfaces": [surface], "vertices": [(x, y, z)], "vertex_tol": [t] (optional),
//   "edges": [{"curve": curve, "v": (v0, v1), "tol": t}],
//   "faces": [{"surface": si, "rev": bool,
//              "loops": [{"outer": bool, "trims": [{"curve": 2D curve, "edge": ei or -1,
//                                                    "rev3d": bool, "vertex": vi (singular trims)}]}]}]
// Trims run in loop order; an outer loop runs counter-clockwise in the
// surface's (u, v), inner loops clockwise (openNURBS's convention, whatever
// the face's m_bRev).
ON_Brep* make_brep(py::dict d, std::string& log_out)
{
    auto* b = new ON_Brep();
    try
    {
        for (auto s : d["surfaces"].cast<py::list>())
            b->AddSurface(make_surface(s));
        auto verts = d["vertices"].cast<std::vector<std::vector<double>>>();
        std::vector<double> vtol;
        if (d.contains("vertex_tol"))
            vtol = dvec(d["vertex_tol"]);
        for (size_t i = 0; i < verts.size(); ++i)
            b->NewVertex(ON_3dPoint(verts[i][0], verts[i][1], verts[i][2]),
                         i < vtol.size() ? vtol[i] : 0.0);
        for (auto he : d["edges"].cast<py::list>())
        {
            py::dict e = he.cast<py::dict>();
            auto v = e["v"].cast<std::vector<int>>();
            const int c3 = b->AddEdgeCurve(make_curve(e["curve"], 3));
            const double tol = e.contains("tol") ? e["tol"].cast<double>() : 0.0;
            if (v[0] < 0 || v[1] < 0 || v[0] >= b->m_V.Count() || v[1] >= b->m_V.Count())
                throw std::invalid_argument("edge vertex out of range");
            b->NewEdge(b->m_V[v[0]], b->m_V[v[1]], c3, nullptr, tol);
        }
        for (auto hf : d["faces"].cast<py::list>())
        {
            py::dict f = hf.cast<py::dict>();
            const int si = f["surface"].cast<int>();
            if (si < 0 || si >= b->m_S.Count())
                throw std::invalid_argument("face surface out of range");
            const int fi = b->NewFace(si).m_face_index;
            b->m_F[fi].m_bRev = f.contains("rev") && f["rev"].cast<bool>();
            for (auto hl : f["loops"].cast<py::list>())
            {
                py::dict l = hl.cast<py::dict>();
                const bool outer = l["outer"].cast<bool>();
                const int li = b->NewLoop(outer ? ON_BrepLoop::outer : ON_BrepLoop::inner, b->m_F[fi]).m_loop_index;
                for (auto ht : l["trims"].cast<py::list>())
                {
                    py::dict t = ht.cast<py::dict>();
                    const int c2 = b->AddTrimCurve(make_curve(t["curve"], 2));
                    const int ei = t.contains("edge") ? t["edge"].cast<int>() : -1;
                    int ti;
                    if (ei >= 0)
                    {
                        if (ei >= b->m_E.Count())
                            throw std::invalid_argument("trim edge out of range");
                        ti = b->NewTrim(b->m_E[ei], t["rev3d"].cast<bool>(), b->m_L[li], c2).m_trim_index;
                    }
                    else
                    {
                        const int vi = t["vertex"].cast<int>();
                        if (vi < 0 || vi >= b->m_V.Count())
                            throw std::invalid_argument("singular trim vertex out of range");
                        ON_Surface::ISO iso = t.contains("iso") ? static_cast<ON_Surface::ISO>(t["iso"].cast<int>())
                                                                : b->m_S[si]->IsIsoparametric(*b->m_C2[c2]);
                        if (iso != ON_Surface::W_iso && iso != ON_Surface::S_iso && iso != ON_Surface::E_iso &&
                            iso != ON_Surface::N_iso)
                            iso = b->m_S[si]->IsIsoparametric(*b->m_C2[c2]);
                        ti = b->NewSingularTrim(b->m_V[vi], b->m_L[li], iso, c2).m_trim_index;
                    }
                    b->m_T[ti].m_tolerance[0] = 0.0;
                    b->m_T[ti].m_tolerance[1] = 0.0;
                }
            }
        }
        b->SetTrimTypeFlags();
        b->SetTrimIsoFlags();
        b->SetTrimBoundingBoxes();
        // openNURBS cannot measure edge tolerances itself (an edge with trims
        // gets ON_UNSET_VALUE, which fails validation): they come from the kernel
        for (int vi = 0; vi < b->m_V.Count(); ++vi)
            if (b->m_V[vi].m_tolerance == ON_UNSET_VALUE)
                b->m_V[vi].m_tolerance = 0.0;
        b->SetVertexTolerances(true);
        ON_wString lt;
        ON_TextLog log(lt);
        if (!b->IsValid(&log))
            log_out = text_of(lt);
    }
    catch (...)
    {
        delete b;
        throw;
    }
    return b;
}

ON_Mesh* make_mesh(py::dict d)
{
    const std::vector<ON_3dPoint> v = points_in(d["vertices"]);
    const std::vector<std::vector<int>> f = faces_in(d["faces"]);
    auto* m = new ON_Mesh((int)f.size(), (int)v.size(), false, false);
    // texture coordinates, one (u, v) per vertex ("uvs": (n, 2)): Rhino maps a mesh's textures with them
    if (d.contains("uvs") && !d["uvs"].is_none())
    {
        auto uv = d["uvs"].cast<py::array_t<double, py::array::c_style | py::array::forcecast>>();
        if (uv.ndim() == 2 && uv.shape(1) == 2 && (size_t)uv.shape(0) == v.size())
        {
            const double* q = uv.data();
            m->m_T.Reserve((int)v.size());
            for (size_t i = 0; i < v.size(); ++i)
                m->m_T.Append(ON_2fPoint((float)q[2 * i], (float)q[2 * i + 1]));
            m->m_Ttag.SetDefaultSurfaceParameterMappingTag();
        }
    }
    // single precision only, as Blender keeps them: SetVertex with a double point also starts the mesh's
    // double-precision vertex array, which openNURBS writes as well, compressed at zlib's slowest level
    // (a 2.75-million-vertex mesh: 11 s)
    m->m_V.Reserve((int)v.size());
    for (const auto& p : v)
        m->m_V.Append(ON_3fPoint(p));
    int fi = 0;
    for (auto& q : f)
    {
        if (q.size() == 3)
            m->SetTriangle(fi++, q[0], q[1], q[2]);
        else if (q.size() == 4)
            m->SetQuad(fi++, q[0], q[1], q[2], q[3]);
    }
    m->ComputeVertexNormals();
    m->Compact();
    return m;
}

ON::LengthUnitSystem unit_from(int code)
{
    return ON::LengthUnitSystemFromUnsigned((unsigned int)code);
}

ON_3dVector vector_from(py::handle h)
{
    auto v = h.cast<std::vector<double>>();
    return ON_3dVector(v.at(0), v.at(1), v.at(2));
}

ON_Xform xform_from(py::handle h)
{
    ON_Xform x(1.0);
    auto rows = h.cast<std::vector<std::vector<double>>>();
    for (int i = 0; i < 4; ++i)
        for (int j = 0; j < 4; ++j)
            x.m_xform[i][j] = rows.at(i).at(j);
    return x;
}

double num(py::dict d, const char* key, double fallback)
{
    return d.contains(key) && !d[key].is_none() ? d[key].cast<double>() : fallback;
}

ON_4fColor color4_from(py::handle h)
{
    auto c = h.cast<std::vector<double>>();
    ON_4fColor out;
    out.SetRGBA((float)c.at(0), (float)c.at(1), (float)c.at(2), c.size() > 3 ? (float)c[3] : 1.0f);
    return out;
}

// A material from write_3dm's "materials" entry: Rhino's simple form, its physically based form ("pbr"), its
// textures ([{"type", "path", "uvw", "amount", "on"}]) and its material channels ("channels": list indices of
// the materials single faces use with it as their object's material; channel 1 is the first). ids: the id
// each listed material gets.
ON_Material material_from(py::dict d, const std::vector<ON_UUID>& ids, size_t self)
{
    ON_Material m;
    m.SetId(ids[self]);
    m.SetName(wide(d["name"].cast<std::string>()));
    m.SetDiffuse(color_from(d["color"]));
    if (d.contains("emission"))
        m.SetEmission(color_from(d["emission"]));
    m.SetTransparency(num(d, "transparency", 0.0));
    m.SetReflectivity(num(d, "reflectivity", 0.0));
    m.SetShine(num(d, "shine", 0.0) * ON_Material::MaxShine);
    m.m_index_of_refraction = num(d, "ior", 1.0);
    m.m_reflection_glossiness = num(d, "reflection_glossiness", 0.0);
    m.m_refraction_glossiness = num(d, "refraction_glossiness", 0.0);
    if (d.contains("fresnel"))
        m.SetFresnelReflections(d["fresnel"].cast<bool>());
    if (d.contains("textures"))
        for (auto ht : d["textures"].cast<py::list>())
        {
            py::dict td = ht.cast<py::dict>();
            ON_Texture t;
            t.m_type = (ON_Texture::TYPE)td["type"].cast<int>();
            t.m_image_file_reference =
                ON_FileReference::CreateFromFullPath(wide(td["path"].cast<std::string>()), false, false);
            t.m_bOn = !td.contains("on") || td["on"].cast<bool>();
            if (td.contains("uvw"))
                t.m_uvw = xform_from(td["uvw"]);
            t.m_blend_constant_A = num(td, "amount", 1.0);
            t.m_mapping_channel_id = 1;
            m.m_textures.Append(t);
        }
    if (d.contains("channels"))
    {
        // Rhino numbers a material's channels 1, 2, 3... in list order (it reads other numbers by position)
        const std::vector<int> ch = d["channels"].cast<std::vector<int>>();
        for (size_t j = 0; j < ch.size(); ++j)
            if (ch[j] >= 0 && (size_t)ch[j] < ids.size())
                m.m_material_channel.Append(ON_UuidIndex(ids[ch[j]], (int)j + 1));
    }
    if (d.contains("pbr") && !d["pbr"].is_none())
    {
        py::dict q = d["pbr"].cast<py::dict>();
        m.ToPhysicallyBased();
        std::shared_ptr<ON_PhysicallyBasedMaterial> p = m.PhysicallyBased();
        if (p)
        {
            p->SetBaseColor(color4_from(q["base_color"]));
            p->SetMetallic(num(q, "metallic", 0.0));
            p->SetRoughness(num(q, "roughness", 0.5));
            p->SetSpecular(num(q, "specular", 0.5));
            p->SetOpacity(num(q, "opacity", 1.0));
            p->SetOpacityIOR(num(q, "opacity_ior", 1.5));
            p->SetOpacityRoughness(num(q, "opacity_roughness", 0.0));
            if (q.contains("emission"))
                p->SetEmission(color4_from(q["emission"]));
            p->SetClearcoat(num(q, "clearcoat", 0.0));
            p->SetClearcoatRoughness(num(q, "clearcoat_roughness", 0.0));
            p->SetSheen(num(q, "sheen", 0.0));
            p->SetSubsurface(num(q, "subsurface", 0.0));
            p->SetAnisotropic(num(q, "anisotropic", 0.0));
            p->SetAlpha(num(q, "alpha", 1.0));
        }
    }
    return m;
}

// A light from write_3dm's "light" object: {"style", "location", "direction", "length", "width", "color",
// "intensity", "spot_angle", "hot_spot", "enabled", "name"}
ON_Light* light_from(py::dict g)
{
    auto* L = new ON_Light();
    L->SetStyle((ON::light_style)g["style"].cast<int>());
    const std::vector<double> p = g["location"].cast<std::vector<double>>();
    L->SetLocation(ON_3dPoint(p.at(0), p.at(1), p.at(2)));
    if (g.contains("direction"))
        L->SetDirection(vector_from(g["direction"]));
    if (g.contains("length"))
        L->SetLength(vector_from(g["length"]));
    if (g.contains("width"))
        L->SetWidth(vector_from(g["width"]));
    if (g.contains("color"))
        L->SetDiffuse(color_from(g["color"]));
    L->SetIntensity(num(g, "intensity", 1.0));
    if (g.contains("spot_angle"))
        L->SetSpotAngleRadians(num(g, "spot_angle", ON_PI / 6.0));
    if (g.contains("hot_spot"))
        L->SetHotSpot(num(g, "hot_spot", 0.5));
    L->Enable(!g.contains("enabled") || g["enabled"].cast<bool>());
    if (g.contains("name"))
        L->SetLightName(wide(g["name"].cast<std::string>()));
    return L;
}

// A named view from write_3dm's "views": {"name", "projection" ("perspective" / "parallel"), "location", "x",
// "y", "z" (the camera's frame), "frustum": (left, right, bottom, top, near, far), "target"}
ON_3dmView view_from(py::dict d)
{
    ON_3dmView v;
    v.m_name = wide(d["name"].cast<std::string>());
    ON_Viewport& vp = v.m_vp;
    vp.SetProjection(d["projection"].cast<std::string>() == "parallel" ? ON::parallel_view : ON::perspective_view);
    const std::vector<double> p = d["location"].cast<std::vector<double>>();
    vp.SetCameraLocation(ON_3dPoint(p.at(0), p.at(1), p.at(2)));
    const ON_3dVector z = vector_from(d["z"]);
    vp.SetCameraDirection(-z);
    vp.SetCameraUp(vector_from(d["y"]));
    auto f = d["frustum"].cast<std::vector<double>>();
    vp.SetFrustum(f.at(0), f.at(1), f.at(2), f.at(3), f.at(4), f.at(5));
    const double w = f.at(1) - f.at(0), h = f.at(3) - f.at(2);
    if (w > 0.0 && h > 0.0)
        vp.SetScreenPort(0, (int)std::lround(1000.0 * w / std::max(w, h)), (int)std::lround(1000.0 * h / std::max(w, h)), 0);
    if (d.contains("target"))
    {
        const std::vector<double> t = d["target"].cast<std::vector<double>>();
        vp.SetTargetPoint(ON_3dPoint(t.at(0), t.at(1), t.at(2)));
    }
    return v;
}

py::dict write_3dm(const std::string& path, py::dict data, int version)
{
    ONX_Model model;
    py::dict settings = data.contains("settings") ? data["settings"].cast<py::dict>() : py::dict();
    ON_3dmUnitsAndTolerances& ut = model.m_settings.m_ModelUnitsAndTolerances;
    ut.m_unit_system = ON_UnitSystem(unit_from(settings.contains("unit_system") ? settings["unit_system"].cast<int>()
                                                                              : (int)ON::LengthUnitSystem::Millimeters));
    ut.m_absolute_tolerance = settings.contains("tolerance") ? settings["tolerance"].cast<double>() : 0.001;
    ut.m_angle_tolerance = settings.contains("angle_tolerance") ? settings["angle_tolerance"].cast<double>()
                                                                : ON_PI / 180.0;
    ut.m_relative_tolerance = 0.01;
    model.AddDefaultLayer(nullptr, ON_Color::UnsetColor);

    // layers in order; a parent comes before its children ("parent": list index or -1)
    std::vector<int> layer_index;
    std::vector<ON_UUID> layer_id;
    if (data.contains("layers"))
        for (auto hl : data["layers"].cast<py::list>())
        {
            py::dict l = hl.cast<py::dict>();
            ON_Layer layer;
            layer.SetName(wide(l["name"].cast<std::string>()));
            if (l.contains("color") && !l["color"].is_none())
                layer.SetColor(color_from(l["color"]));
            const int parent = l.contains("parent") ? l["parent"].cast<int>() : -1;
            if (parent >= 0 && parent < (int)layer_id.size())
                layer.SetParentLayerId(layer_id[parent]);
            if (l.contains("visible"))
                layer.SetVisible(l["visible"].cast<bool>());
            ON_ModelComponentReference ref = model.AddModelComponent(layer, true);
            const ON_ModelComponent* c = ref.ModelComponent();
            if (c == nullptr)
                throw std::runtime_error("could not add a layer");
            layer_index.push_back(c->Index());
            layer_id.push_back(c->Id());
        }

    // files inside the .3dm (textures): {path as the textures name it: bytes}
    if (data.contains("files"))
        for (auto kv : data["files"].cast<py::dict>())
        {
            const std::string bytes = kv.second.cast<std::string>();
            ON_Buffer buf;
            buf.Write(bytes.size(), bytes.data());
            buf.SeekFromStart(0);
            ON_EmbeddedFile ef;
            if (!ef.LoadFromBuffer(buf))
                throw std::runtime_error("could not embed a texture file");
            ef.SetFilename(wide(kv.first.cast<std::string>()));
            model.AddModelComponent(ef, true);
        }

    // materials: every listed one gets its id first (material channels name each other)
    std::vector<int> material_index;
    if (data.contains("materials"))
    {
        py::list ml = data["materials"].cast<py::list>();
        std::vector<ON_UUID> ids(ml.size());
        for (auto& id : ids)
            id = ON_CreateId();
        for (size_t i = 0; i < ml.size(); ++i)
        {
            const ON_Material m = material_from(ml[i].cast<py::dict>(), ids, i);
            ON_ModelComponentReference ref = model.AddModelComponent(m, true);
            const ON_ModelComponent* c = ref.ModelComponent();
            if (c == nullptr)
                throw std::runtime_error("could not add a material");
            material_index.push_back(c->Index());
        }
    }

    // texture mappings of objects (planar, box...), added once each: {bytes: model id}
    std::map<std::string, ON_UUID> mapping_ids;

    py::dict report;
    py::list problems;
    int written = 0;
    int k = -1;
    std::vector<ON_UUID> idef_id;

    // an object's attributes: name, layer, colour, material, texture mapping, user strings
    auto make_attrs = [&](py::dict o, bool in_definition) {
        ON_3dmObjectAttributes attrs;
        if (o.contains("name"))
            attrs.m_name = wide(o["name"].cast<std::string>());
        const int layer = o.contains("layer") ? o["layer"].cast<int>() : -1;
        if (layer >= 0 && layer < (int)layer_index.size())
            attrs.m_layer_index = layer_index[layer];
        if (o.contains("color") && !o["color"].is_none())
        {
            attrs.SetColorSource(ON::color_from_object);
            attrs.m_color = color_from(o["color"]);
        }
        const int mi = o.contains("material") && !o["material"].is_none() ? o["material"].cast<int>() : -1;
        if (mi >= 0 && mi < (int)material_index.size())
        {
            attrs.SetMaterialSource(ON::material_from_object);
            attrs.m_material_index = material_index[mi];
        }
        if (o.contains("mapping") && !o["mapping"].is_none())
        {
            // {"bytes", "xform", "plugin", "channel"}: the mapping Rhino gave the object (imported), kept
            py::dict mp = o["mapping"].cast<py::dict>();
            const std::string key = mp["bytes"].cast<std::string>();
            auto it = mapping_ids.find(key);
            if (it == mapping_ids.end())
            {
                std::unique_ptr<ON_Object> p = object_from_bytes(key);
                const ON_TextureMapping* tm = ON_TextureMapping::Cast(p.get());
                if (tm != nullptr)
                {
                    ON_TextureMapping copy(*tm);
                    copy.SetId(ON_CreateId());
                    ON_ModelComponentReference ref = model.AddModelComponent(copy, true);
                    if (ref.ModelComponent() != nullptr)
                        it = mapping_ids.emplace(key, ref.ModelComponent()->Id()).first;
                }
            }
            if (it != mapping_ids.end())
            {
                const ON_UUID plugin = ON_UuidFromString(mp["plugin"].cast<std::string>().c_str());
                const int ch = mp.contains("channel") ? mp["channel"].cast<int>() : 1;
                ON_MappingRef* r = attrs.m_rendering_attributes.AddMappingRef(plugin);
                if (r != nullptr && r->AddMappingChannel(ch, it->second))
                    for (int i = 0; i < r->m_mapping_channels.Count(); ++i)
                        if (r->m_mapping_channels[i].m_mapping_channel_id == ch)
                            r->m_mapping_channels[i].m_object_xform = xform_from(mp["xform"]);
            }
        }
        if (o.contains("user_strings"))
            for (auto kv : o["user_strings"].cast<py::dict>())
                attrs.SetUserString(wide(kv.first.cast<std::string>()), wide(kv.second.cast<std::string>()));
        if (in_definition)
            attrs.SetMode(ON::idef_object);
        return attrs;
    };
    auto add_geometry = [&](ON_Object* geom, const ON_3dmObjectAttributes& attrs, ON_SimpleArray<ON_UUID>* ids) {
        ON_ModelComponentReference ref = model.AddManagedModelGeometryComponent(geom, new ON_3dmObjectAttributes(attrs));
        const ON_ModelGeometryComponent* mg = ON_ModelGeometryComponent::Cast(ref.ModelComponent());
        const ON_3dmObjectAttributes* a = mg ? mg->Attributes(nullptr) : nullptr;
        if (a == nullptr)
            throw std::runtime_error("could not add an object");
        ++written;
        if (ids != nullptr)
            ids->Append(a->m_uuid);
    };
    auto definition_of = [&](py::dict g) {
        const int di = g["definition"].cast<int>();
        if (di < 0 || di >= (int)idef_id.size())
            throw std::invalid_argument("instance of an unknown block definition");
        return idef_id[di];
    };

    // one object (geometry + attributes) into the model, its id appended to ids (if given); an "instances"
    // object is many block instances of one block: {"definition", "xforms": (n, 4, 4) array}
    auto add_object = [&](py::dict o, bool in_definition, ON_SimpleArray<ON_UUID>* ids) {
        ++k;
        const std::string kind = o["kind"].cast<std::string>();
        if (kind == "instances")
        {
            py::dict g = o["geometry"].cast<py::dict>();
            const ON_UUID def = definition_of(g);
            const auto X = xforms_in(g["xforms"]);
            const double* x = X.data();
            const ON_3dmObjectAttributes attrs = make_attrs(o, in_definition);
            const py::ssize_t n = X.shape(0);
            for (py::ssize_t i = 0; i < n; ++i, x += 16)
            {
                auto* r = new ON_InstanceRef();
                r->m_instance_definition_uuid = def;
                for (int a = 0; a < 4; ++a)
                    for (int b = 0; b < 4; ++b)
                        r->m_xform.m_xform[a][b] = x[4 * a + b];
                add_geometry(r, attrs, ids);
            }
            return;
        }
        ON_Object* geom = nullptr;
        std::string log;
        if (kind == "brep")
            geom = make_brep(o["geometry"].cast<py::dict>(), log);
        else if (kind == "curve")
            geom = make_curve(o["geometry"], 3);
        else if (kind == "mesh")
            geom = make_mesh(o["geometry"].cast<py::dict>());
        else if (kind == "points")
        {
            // {"points": (n, 3) array or [(x, y, z)]}: one point an ON_Point, more an ON_PointCloud
            const std::vector<ON_3dPoint> P = points_in(o["geometry"].cast<py::dict>()["points"]);
            if (P.size() == 1)
                geom = new ON_Point(P[0]);
            else
            {
                auto* pc = new ON_PointCloud();
                pc->m_P.Reserve((int)P.size());
                for (const auto& p : P)
                    pc->m_P.Append(p);
                geom = pc;
            }
        }
        else if (kind == "instance")
        {
            py::dict g = o["geometry"].cast<py::dict>();
            auto* r = new ON_InstanceRef();
            r->m_instance_definition_uuid = definition_of(g);
            auto rows = g["xform"].cast<std::vector<std::vector<double>>>();
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    r->m_xform.m_xform[i][j] = rows.at(i).at(j);
            geom = r;
        }
        else if (kind == "rhino")
        {
            // a body as Rhino wrote it (read with lazy_breps, never built): {"bytes", "xform": 4 x 4 rows}
            py::dict g = o["geometry"].cast<py::dict>();
            std::unique_ptr<ON_Object> p = object_from_bytes(std::string(g["bytes"].cast<py::bytes>()));
            ON_Geometry* gg = ON_Geometry::Cast(p.get());
            if (gg == nullptr)
                throw std::invalid_argument("the bytes hold no geometry");
            ON_Xform x(1.0);
            if (g.contains("xform"))
            {
                auto rows = g["xform"].cast<std::vector<std::vector<double>>>();
                for (int i = 0; i < 4; ++i)
                    for (int j = 0; j < 4; ++j)
                        x.m_xform[i][j] = rows.at(i).at(j);
            }
            // a mirroring transform turns the body over as well (openNURBS keeps each face's side, so a
            // mirrored solid would face inwards): as the add-on's own bodies are turned (pivot, flip_text)
            const bool mirror = x.Determinant() < 0.0;
            if (mirror && ON_Brep::Cast(gg) == nullptr)
            {
                ON_Brep* b = gg->BrepForm(nullptr);
                if (b == nullptr)
                    throw std::runtime_error("could not mirror a body");
                p.reset(b);
                gg = b;
            }
            if (!x.IsIdentity() && !gg->Transform(x))
            {
                // an extrusion that cannot take this transform (a shear, say): its brep can
                ON_Brep* b = gg->BrepForm(nullptr);
                if (b == nullptr || !b->Transform(x))
                {
                    delete b;
                    throw std::runtime_error("could not move a body to the file's place and units");
                }
                p.reset(b);
                gg = b;
            }
            if (mirror)
                ON_Brep::Cast(gg)->Flip();
            if (const ON_Brep* b = ON_Brep::Cast(gg))
            {
                ON_wString s;
                ON_TextLog tl(s);
                if (!b->IsValid(&tl))
                    log = text_of(s);
            }
            geom = p.release();
        }
        else if (kind == "light")
            geom = light_from(o["geometry"].cast<py::dict>());
        else
            throw std::invalid_argument("unknown object kind: " + kind);
        // per-face materials: "face_channels" (per face, a channel of the object's material: its "channels"
        // entry 1, 2...; 0 for the object's own material)
        if (ON_Brep* b = ON_Brep::Cast(geom))
        {
            std::vector<int> fc;
            if (o.contains("face_channels") && !o["face_channels"].is_none())
                fc = o["face_channels"].cast<std::vector<int>>();
            for (int fi = 0; fi < b->m_F.Count(); ++fi)
            {
                if (fi < (int)fc.size() && fc[fi] > 0)
                    b->m_F[fi].SetMaterialChannelIndex(fc[fi]);
                else
                    b->m_F[fi].ClearMaterialChannelIndex();
            }
        }
        if (!log.empty())
        {
            py::dict p;
            p["object"] = k;
            p["name"] = o.contains("name") ? o["name"] : py::str("");
            p["log"] = log;
            problems.append(p);
        }
        add_geometry(geom, make_attrs(o, in_definition), ids);
    };

    // block definitions, in order (a nested block's definition comes before the ones that use it):
    // "definitions": [{"name", "objects": [object]}]; "instance" objects name one by its list index
    if (data.contains("definitions"))
        for (auto hd : data["definitions"].cast<py::list>())
        {
            py::dict d = hd.cast<py::dict>();
            ON_SimpleArray<ON_UUID> ids;
            for (auto ho : d["objects"].cast<py::list>())
                add_object(ho.cast<py::dict>(), true, &ids);
            ON_InstanceDefinition idef;
            idef.SetName(wide(d["name"].cast<std::string>()));
            idef.SetInstanceGeometryIdList(ids);
            ON_ModelComponentReference ref = model.AddModelComponent(idef, true);
            const ON_ModelComponent* c = ref.ModelComponent();
            if (c == nullptr)
                throw std::runtime_error("could not add a block definition");
            idef_id.push_back(c->Id());
        }
    for (auto ho : data["objects"].cast<py::list>())
        add_object(ho.cast<py::dict>(), false, nullptr);
    if (data.contains("views"))
        for (auto hv : data["views"].cast<py::list>())
            model.m_settings.m_named_views.Append(view_from(hv.cast<py::dict>()));

    ON_wString lt;
    ON_TextLog log(lt);
    // into memory first, then to the file in one write: openNURBS writes a file in small pieces and seeks
    // back to fill in each chunk's length, one system call each (300,000 block instances: 7 of 8 s)
    bool ok;
    std::string why;
    {
        py::gil_scoped_release nogil;
        ON_Write3dmBufferArchive archive(0, 0, version, ON::Version());
        archive.SetArchiveFullPath(static_cast<const wchar_t*>(ON_wString(path.c_str())));
        ok = model.Write(archive, version, &log);
        if (ok)
        {
            FILE* fp = ON::OpenFile(path.c_str(), "wb");
            if (fp == nullptr)
            {
                ok = false;
                why = "could not open the file to write";
            }
            else
            {
                const size_t n = archive.SizeOfArchive();
                ok = std::fwrite(archive.Buffer(), 1, n, fp) == n;
                ok = (ON::CloseFile(fp) == 0) && ok;
                if (!ok)
                    why = "could not write the whole file (disk full?)";
            }
        }
    }
    if (!ok)
        throw std::runtime_error("could not write the .3dm file: " + (why.empty() ? text_of(lt) : why));
    report["objects"] = written;
    report["problems"] = problems;
    return report;
}

// Validity of a brep built from the same data as write_3dm takes (tests).
py::dict check_brep(py::dict d)
{
    std::string log;
    ON_Brep* b = make_brep(d, log);
    py::dict r;
    r["valid"] = log.empty();
    r["log"] = log;
    r["solid"] = b->IsSolid();
    r["faces"] = b->m_F.Count();
    r["edges"] = b->m_E.Count();
    delete b;
    return r;
}

}  // namespace

namespace {

// What the import options show before importing: units, object counts by kind,
// brep faces and the overall box of the visible model (block instances placed).
py::dict peek_3dm(const std::string& path)
{
    FileKey key;
    std::unique_ptr<ONX_Model> owned = load_model(path, key);
    const ONX_Model& model = *owned;
    DefinitionBoxes boxes(model);
    py::dict out;
    const ON_3dmUnitsAndTolerances& ut = model.m_settings.m_ModelUnitsAndTolerances;
    out["unit_system"] = (int)ut.m_unit_system.UnitSystem();
    out["meters_per_unit"] = ut.m_unit_system.MetersPerUnit(ON_DBL_QNAN);
    out["tolerance"] = ut.m_absolute_tolerance;
    out["archive_version"] = model.m_3dm_file_version;
    std::map<std::string, int> counts;
    int faces = 0, layers = 0, blocks = 0;
    ON_BoundingBox box;
    {
        ONX_ModelComponentIterator it(model, ON_ModelComponent::Type::Layer);
        for (const ON_ModelComponent* c = it.FirstComponent(); c != nullptr; c = it.NextComponent())
            layers += ON_Layer::Cast(c) != nullptr;
    }
    {
        ONX_ModelComponentIterator it(model, ON_ModelComponent::Type::InstanceDefinition);
        for (const ON_ModelComponent* c = it.FirstComponent(); c != nullptr; c = it.NextComponent())
            blocks += ON_InstanceDefinition::Cast(c) != nullptr;
    }
    ONX_ModelComponentIterator it(model, ON_ModelComponent::Type::ModelGeometry);
    for (const ON_ModelComponent* c = it.FirstComponent(); c != nullptr; c = it.NextComponent())
    {
        const ON_ModelGeometryComponent* mg = ON_ModelGeometryComponent::Cast(c);
        const ON_Geometry* g = mg ? mg->Geometry(nullptr) : nullptr;
        const ON_3dmObjectAttributes* a = mg ? mg->Attributes(nullptr) : nullptr;
        if (g == nullptr || (a != nullptr && a->IsInstanceDefinitionObject()))
            continue;
        std::string kind = "other";
        if (const ON_Brep* b = ON_Brep::Cast(g))
        {
            kind = "brep";
            faces += b->m_F.Count();
        }
        else if (const ON_Extrusion* x = ON_Extrusion::Cast(g))
        {
            kind = "brep";
            if (ON_Brep* b = x->BrepForm(nullptr))
            {
                faces += b->m_F.Count();
                delete b;
            }
        }
        else if (ON_SubD::Cast(g))
            kind = "subd";
        else if (ON_Surface::Cast(g))
        {
            kind = "brep";
            faces += 1;
        }
        else if (ON_Curve::Cast(g))
            kind = "curve";
        else if (ON_Mesh::Cast(g))
            kind = "mesh";
        else if (ON_Point::Cast(g) || ON_PointCloud::Cast(g))
            kind = "points";
        else if (ON_InstanceRef::Cast(g))
            kind = "instance";
        counts[kind] += 1;
        if (const ON_InstanceRef* ir = ON_InstanceRef::Cast(g))
            box.Union(boxes.placed(*ir));
        else if (kind != "other")
            box.Union(g->BoundingBox());
    }
    {
        ONX_ModelComponentIterator lit(model, ON_ModelComponent::Type::RenderLight);
        for (const ON_ModelComponent* c = lit.FirstComponent(); c != nullptr; c = lit.NextComponent())
            counts["light"] += 1;
        int materials = 0;
        ONX_ModelComponentIterator mit(model, ON_ModelComponent::Type::RenderMaterial);
        for (const ON_ModelComponent* c = mit.FirstComponent(); c != nullptr; c = mit.NextComponent())
            materials += ON_Material::Cast(c) != nullptr;
        out["materials"] = materials;
        out["views"] = model.m_settings.m_named_views.Count();
    }
    py::dict cd;
    for (const auto& kv : counts)
        cd[py::str(kv.first)] = kv.second;
    out["counts"] = cd;
    out["faces"] = faces;
    out["layers"] = layers;
    out["blocks"] = blocks;
    out["bbox"] = box_tuple(box);
    keep_model(std::move(owned), key);           // for the read_3dm that usually follows
    return out;
}

}  // namespace

void bind_3dm(py::module_& ext)
{
    ext.def("peek_3dm", &peek_3dm, py::arg("path"),
            "A .3dm file's units, tolerance, object counts by kind, brep face count, layer and block counts and "
            "the overall box of its objects (block instances placed), without converting any geometry.");
    ext.def("read_3dm", &read_3dm, py::arg("path"), py::arg("group_instances") = false,
            py::arg("lazy_breps") = false,
            "Read a Rhino .3dm file: settings, layers, materials, block definitions and objects as plain data "
            "(breps as topology tables with clamped NURBS geometry; points and mesh data as numpy arrays), and "
            "the overall box (bbox). group_instances: plain block instances (no name, no user strings, shown) "
            "come as instance_groups, one (N, 4, 4) array of transforms per layer, block, colour and material. "
            "lazy_breps: a brep or extrusion with a saved render mesh comes as {lazy, on_bytes, saved_mesh, "
            "face_count, edge_count, solid, natural, edge_lines, nets} instead of its topology tables (rhino_body turns "
            "the bytes into those). Takes the model peek_3dm kept for this file instead of reading it again.");
    ext.def("rhino_body",
            [](py::bytes b) {
                std::unique_ptr<ON_Object> p = object_from_bytes(std::string(b));
                const ON_Geometry* g = ON_Geometry::Cast(p.get());
                if (g == nullptr)
                    throw std::invalid_argument("the bytes hold no geometry");
                py::dict o;
                geometry_entry(g, o);
                if (o["kind"].cast<std::string>() != "brep")
                    throw std::invalid_argument("the bytes hold no brep or extrusion");
                py::dict d = o["geometry"];         // (a dict, not an accessor into o, which ends here)
                return d;
            },
            py::arg("on_bytes"),
            "The brep data (as read_3dm gives a brep) of a body read with lazy_breps, from its on_bytes.");
    ext.def("forget_3dm", &forget_3dm, "Free the model peek_3dm kept.");
    ext.def("texture_coords",
            [](py::bytes mapping, py::object xform, py::object vertices, py::object normals) {
                std::unique_ptr<ON_Object> p = object_from_bytes(std::string(mapping));
                const ON_TextureMapping* tm = ON_TextureMapping::Cast(p.get());
                if (tm == nullptr)
                    throw std::invalid_argument("the bytes hold no texture mapping");
                ON_Xform x(1.0);
                if (!xform.is_none())
                {
                    auto rows = xform.cast<std::vector<std::vector<double>>>();
                    for (int i = 0; i < 4; ++i)
                        for (int j = 0; j < 4; ++j)
                            x.m_xform[i][j] = rows.at(i).at(j);
                }
                const std::vector<ON_3dPoint> P = points_in(vertices);
                const std::vector<ON_3dPoint> N = points_in(normals);
                if (N.size() != P.size())
                    throw std::invalid_argument("one normal per vertex");
                ON_Mesh m(0, (int)P.size(), true, false);
                for (size_t i = 0; i < P.size(); ++i)
                {
                    m.m_V.Append(ON_3fPoint(P[i]));
                    m.m_N.Append(ON_3fVector(ON_3dVector(N[i].x, N[i].y, N[i].z)));
                }
                const ON_TextureCoordinates* tc =
                    m.SetCachedTextureCoordinatesEx(*tm, x.IsIdentity() ? nullptr : &x, false, false);
                if (tc == nullptr || tc->m_T.Count() != (int)P.size())
                    throw std::runtime_error("openNURBS could not map these points");
                std::vector<float> uv;
                uv.reserve(2 * P.size());
                for (int i = 0; i < tc->m_T.Count(); ++i)
                {
                    uv.push_back(tc->m_T[i].x);
                    uv.push_back(tc->m_T[i].y);
                }
                return uv_array(uv);
            },
            py::arg("mapping"), py::arg("xform"), py::arg("vertices"), py::arg("normals"),
            "Texture coordinates (n, 2) of points with normals (in the .3dm's coordinates) through a Rhino texture "
            "mapping read by read_3dm (an object's 'mapping': its bytes and its object transform), as Rhino "
            "computes them.");
    ext.def("write_3dm", &write_3dm, py::arg("path"), py::arg("data"), py::arg("version") = 0,
            "Write plain data (settings, layers, block definitions, objects: brep / curve / mesh / instance) as a Rhino .3dm file. version 0 is "
            "the newest openNURBS writes (Rhino 8); 7, 6, ... for older Rhinos. Returns a report with any brep "
            "openNURBS finds invalid.");
    ext.def("check_3dm_brep", &check_brep, py::arg("data"),
            "Build the openNURBS brep write_3dm would write from this data and validate it.");
}
