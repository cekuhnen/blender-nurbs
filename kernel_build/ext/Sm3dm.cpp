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

#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <algorithm>
#include <map>
#include <string>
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

py::dict mesh_dict(const ON_Mesh& m)
{
    py::dict d;
    py::list v, f, uv;
    for (int i = 0; i < m.VertexCount(); ++i)
    {
        const ON_3dPoint p = m.Vertex(i);
        v.append(py::make_tuple(p.x, p.y, p.z));
    }
    for (int i = 0; i < m.FaceCount(); ++i)
    {
        const ON_MeshFace& q = m.m_F[i];
        if (q.IsTriangle())
            f.append(py::make_tuple(q.vi[0], q.vi[1], q.vi[2]));
        else
            f.append(py::make_tuple(q.vi[0], q.vi[1], q.vi[2], q.vi[3]));
    }
    if (m.HasTextureCoordinates())
        for (int i = 0; i < m.m_T.Count(); ++i)
            uv.append(py::make_tuple(m.m_T[i].x, m.m_T[i].y));
    d["vertices"] = v;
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

// kind + geometry dict of a model object; ("other", class name) when not read
void geometry_entry(const ON_Geometry* g, py::dict& o)
{
    o["class"] = std::string(g->ClassId()->ClassName());
    if (const ON_Brep* b = ON_Brep::Cast(g))
    {
        o["kind"] = "brep";
        o["geometry"] = brep_dict(*b);
        return;
    }
    if (const ON_Extrusion* x = ON_Extrusion::Cast(g))
    {
        ON_Brep* b = x->BrepForm(nullptr);
        if (b != nullptr)
        {
            o["kind"] = "brep";
            o["geometry"] = brep_dict(*b);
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
        o["kind"] = "points";
        py::list pts;
        pts.append(py::make_tuple(p->point.x, p->point.y, p->point.z));
        o["geometry"] = pts;
        return;
    }
    if (const ON_PointCloud* pc = ON_PointCloud::Cast(g))
    {
        o["kind"] = "points";
        py::list pts;
        for (int i = 0; i < pc->m_P.Count(); ++i)
            pts.append(py::make_tuple(pc->m_P[i].x, pc->m_P[i].y, pc->m_P[i].z));
        o["geometry"] = pts;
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

py::dict read_3dm(const std::string& path)
{
    ONX_Model model;
    ON_wString log_text;
    ON_TextLog log(log_text);
    bool ok;
    {
        py::gil_scoped_release nogil;
        ok = model.Read(path.c_str(), &log);
    }
    if (!ok)
        throw std::runtime_error("could not read the .3dm file: " + text_of(log_text));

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
            layers.append(d);
        }
    }
    out["layers"] = layers;

    py::list materials;
    {
        ONX_ModelComponentIterator it(model, ON_ModelComponent::Type::RenderMaterial);
        for (const ON_ModelComponent* c = it.FirstComponent(); c != nullptr; c = it.NextComponent())
        {
            const ON_Material* m = ON_Material::Cast(c);
            if (m == nullptr)
                continue;
            py::dict d;
            d["index"] = m->Index();
            d["name"] = utf8(m->Name());
            d["color"] = color_tuple(m->Diffuse());
            d["transparency"] = m->Transparency();
            materials.append(d);
        }
    }
    out["materials"] = materials;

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
            py::dict o;
            geometry_entry(g, o);
            if (a != nullptr)
            {
                o["id"] = id_str(a->m_uuid);
                o["name"] = utf8(a->m_name);
                o["layer"] = a->m_layer_index;
                o["color"] = a->ColorSource() == ON::color_from_object ? py::object(color_tuple(a->m_color))
                                                                         : py::object(py::none());
                o["material"] = a->MaterialSource() == ON::material_from_object ? a->m_material_index : -1;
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
    return out;
}

// ---------------------------------------------------------------------------
// dict -> openNURBS geometry
// ---------------------------------------------------------------------------

std::vector<double> dvec(py::handle h)
{
    return h.cast<std::vector<double>>();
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
    auto v = d["vertices"].cast<std::vector<std::vector<double>>>();
    auto f = d["faces"].cast<std::vector<std::vector<int>>>();
    auto* m = new ON_Mesh((int)f.size(), (int)v.size(), false, false);
    for (auto& p : v)
        m->SetVertex(m->VertexCount(), ON_3dPoint(p[0], p[1], p[2]));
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

    py::dict report;
    py::list problems;
    int written = 0;
    int k = -1;
    std::vector<ON_UUID> idef_id;

    // one object (geometry + attributes) into the model; its id
    auto add_object = [&](py::dict o, bool in_definition) -> ON_UUID {
        ++k;
        const std::string kind = o["kind"].cast<std::string>();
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
            // {"points": [(x, y, z)]}: one point an ON_Point, more an ON_PointCloud
            auto P = o["geometry"].cast<py::dict>()["points"].cast<std::vector<std::vector<double>>>();
            if (P.size() == 1)
                geom = new ON_Point(ON_3dPoint(P[0].at(0), P[0].at(1), P[0].at(2)));
            else
            {
                auto* pc = new ON_PointCloud();
                for (const auto& p : P)
                    pc->AppendPoint(ON_3dPoint(p.at(0), p.at(1), p.at(2)));
                geom = pc;
            }
        }
        else if (kind == "instance")
        {
            py::dict g = o["geometry"].cast<py::dict>();
            const int di = g["definition"].cast<int>();
            if (di < 0 || di >= (int)idef_id.size())
                throw std::invalid_argument("instance of an unknown block definition");
            auto* r = new ON_InstanceRef();
            r->m_instance_definition_uuid = idef_id[di];
            auto rows = g["xform"].cast<std::vector<std::vector<double>>>();
            for (int i = 0; i < 4; ++i)
                for (int j = 0; j < 4; ++j)
                    r->m_xform.m_xform[i][j] = rows.at(i).at(j);
            geom = r;
        }
        else
            throw std::invalid_argument("unknown object kind: " + kind);
        if (!log.empty())
        {
            py::dict p;
            p["object"] = k;
            p["name"] = o.contains("name") ? o["name"] : py::str("");
            p["log"] = log;
            problems.append(p);
        }
        auto* attrs = new ON_3dmObjectAttributes();
        if (o.contains("name"))
            attrs->m_name = wide(o["name"].cast<std::string>());
        const int layer = o.contains("layer") ? o["layer"].cast<int>() : -1;
        if (layer >= 0 && layer < (int)layer_index.size())
            attrs->m_layer_index = layer_index[layer];
        if (o.contains("color") && !o["color"].is_none())
        {
            attrs->SetColorSource(ON::color_from_object);
            attrs->m_color = color_from(o["color"]);
        }
        if (o.contains("user_strings"))
            for (auto kv : o["user_strings"].cast<py::dict>())
                attrs->SetUserString(wide(kv.first.cast<std::string>()), wide(kv.second.cast<std::string>()));
        if (in_definition)
            attrs->SetMode(ON::idef_object);
        ON_ModelComponentReference ref = model.AddManagedModelGeometryComponent(geom, attrs);
        const ON_ModelGeometryComponent* mg = ON_ModelGeometryComponent::Cast(ref.ModelComponent());
        const ON_3dmObjectAttributes* a = mg ? mg->Attributes(nullptr) : nullptr;
        if (a == nullptr)
            throw std::runtime_error("could not add an object");
        ++written;
        return a->m_uuid;
    };

    // block definitions, in order (a nested block's definition comes before the ones that use it):
    // "definitions": [{"name", "objects": [object]}]; "instance" objects name one by its list index
    if (data.contains("definitions"))
        for (auto hd : data["definitions"].cast<py::list>())
        {
            py::dict d = hd.cast<py::dict>();
            ON_SimpleArray<ON_UUID> ids;
            for (auto ho : d["objects"].cast<py::list>())
                ids.Append(add_object(ho.cast<py::dict>(), true));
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
        add_object(ho.cast<py::dict>(), false);

    ON_wString lt;
    ON_TextLog log(lt);
    bool ok;
    {
        py::gil_scoped_release nogil;
        ok = model.Write(path.c_str(), version, &log);
    }
    if (!ok)
        throw std::runtime_error("could not write the .3dm file: " + text_of(lt));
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

// The box of an instance's definition, in definition space (nested blocks to a depth of 8).
ON_BoundingBox definition_box(const ONX_Model& model, const ON_UUID& def_id, int depth)
{
    ON_BoundingBox box;
    if (depth > 8)
        return box;
    const ON_ModelComponentReference r = model.ComponentFromId(ON_ModelComponent::Type::InstanceDefinition, def_id);
    const ON_InstanceDefinition* idef = ON_InstanceDefinition::Cast(r.ModelComponent());
    if (idef == nullptr)
        return box;
    const ON_SimpleArray<ON_UUID>& ids = idef->InstanceGeometryIdList();
    for (int k = 0; k < ids.Count(); ++k)
    {
        const ON_ModelComponentReference gr = model.ComponentFromId(ON_ModelComponent::Type::ModelGeometry, ids[k]);
        const ON_ModelGeometryComponent* mg = ON_ModelGeometryComponent::Cast(gr.ModelComponent());
        const ON_Geometry* g = mg ? mg->Geometry(nullptr) : nullptr;
        if (g == nullptr)
            continue;
        if (const ON_InstanceRef* ir = ON_InstanceRef::Cast(g))
        {
            ON_BoundingBox b = definition_box(model, ir->m_instance_definition_uuid, depth + 1);
            if (b.IsValid())
            {
                b.Transform(ir->m_xform);
                box.Union(b);
            }
        }
        else
            box.Union(g->BoundingBox());
    }
    return box;
}

// What the import options show before importing: units, object counts by kind,
// brep faces and the overall box of the visible model (block instances placed).
py::dict peek_3dm(const std::string& path)
{
    ONX_Model model;
    ON_wString log_text;
    ON_TextLog log(log_text);
    bool ok;
    {
        py::gil_scoped_release nogil;
        ok = model.Read(path.c_str(), &log);
    }
    if (!ok)
        throw std::runtime_error("could not read the .3dm file: " + text_of(log_text));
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
        {
            ON_BoundingBox b = definition_box(model, ir->m_instance_definition_uuid, 0);
            if (b.IsValid())
            {
                b.Transform(ir->m_xform);
                box.Union(b);
            }
        }
        else if (kind != "other")
            box.Union(g->BoundingBox());
    }
    py::dict cd;
    for (const auto& kv : counts)
        cd[py::str(kv.first)] = kv.second;
    out["counts"] = cd;
    out["faces"] = faces;
    out["layers"] = layers;
    out["blocks"] = blocks;
    if (box.IsValid())
        out["bbox"] = py::make_tuple(py::make_tuple(box.m_min.x, box.m_min.y, box.m_min.z),
                                     py::make_tuple(box.m_max.x, box.m_max.y, box.m_max.z));
    else
        out["bbox"] = py::none();
    return out;
}

}  // namespace

void bind_3dm(py::module_& ext)
{
    ext.def("peek_3dm", &peek_3dm, py::arg("path"),
            "A .3dm file's units, tolerance, object counts by kind, brep face count, layer and block counts and "
            "the overall box of its objects (block instances placed), without converting any geometry.");
    ext.def("read_3dm", &read_3dm, py::arg("path"),
            "Read a Rhino .3dm file: settings, layers, materials, block definitions and objects as plain data "
            "(breps as topology tables with clamped NURBS geometry).");
    ext.def("write_3dm", &write_3dm, py::arg("path"), py::arg("data"), py::arg("version") = 0,
            "Write plain data (settings, layers, block definitions, objects: brep / curve / mesh / instance) as a Rhino .3dm file. version 0 is "
            "the newest openNURBS writes (Rhino 8); 7, 6, ... for older Rhinos. Returns a report with any brep "
            "openNURBS finds invalid.");
    ext.def("check_3dm_brep", &check_brep, py::arg("data"),
            "Build the openNURBS brep write_3dm would write from this data and validate it.");
}
