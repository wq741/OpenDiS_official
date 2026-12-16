#pragma once
#include "motion_trace.h"
#include <vector>

namespace ExaDiS {
// Host-side diagnostic for the single CPU simulation in the formal driver.
struct StepMotion {
    struct Node {
        NodeTag tag;
        Vec3 start, current, delta;
    };
    struct Edge {
        int a, b;
        Vec3 initial;
        bool ambiguous;
    };
    std::vector<Node> nodes;
    std::vector<Edge> edges;
    int accepted = 0, restored = 0;

    static bool enabled() {
        static const bool active = std::getenv("EXADIS_STEP_MOTION") != nullptr;
        return active;
    }
    static StepMotion& instance() {
        static StepMotion motion;
        return motion;
    }
    template<class Nodes, class Positions>
    void add(DeviceDisNet* net, const Nodes& state, const Positions& start,
             const Positions& raw, bool keep) {
        if (!accepted) {
            for (int i=0; i<net->Nnodes_local; ++i)
                nodes.push_back({state(i).tag,start(i),start(i),Vec3(0.)});
            auto segs = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(),net->segs);
            for (int k=0; k<net->Nsegs_local; ++k) {
                int a=segs(k).n1,b=segs(k).n2;
                edges.push_back({a,b,net->cell.pbc_position(start(a),start(b))-start(a),false});
            }
        }
        if (int(nodes.size())!=net->Nnodes_local) throw std::runtime_error("RKF node count changed");
        ++accepted;
        if (!keep) ++restored;
        for (int i=0; i<net->Nnodes_local; ++i) {
            auto& n=nodes[i];
            if (!(n.tag==state(i).tag) || (n.current-start(i)).norm2()>1e-16)
                throw std::runtime_error("RKF tag or retained start mismatch");
            if (keep) {
                n.delta += raw(i)-start(i);
                n.current=state(i).pos;
            }
        }
        if (keep) {
            Vec3 half=0.5*Vec3(net->cell.H.xx(),net->cell.H.yy(),net->cell.H.zz());
            for (auto& e: edges) {
                Vec3 sep=e.initial+nodes[e.b].delta-nodes[e.a].delta;
                e.ambiguous |= fabs(sep.x)>=half.x-1e-8 || fabs(sep.y)>=half.y-1e-8 || fabs(sep.z)>=half.z-1e-8;
            }
        }
    }
    void finish() {
        MotionTrace out;
        if (!out.file) throw std::runtime_error("Missing trace destination");
        fprintf(out.file,"summary %d %d %zu\n",accepted,restored,nodes.size());
        for (const auto& n:nodes) {
            fprintf(out.file,"node %d %d %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g %.17g\n",
                    n.tag.domain,n.tag.index,n.start.x,n.start.y,n.start.z,n.delta.x,n.delta.y,n.delta.z,
                    n.current.x,n.current.y,n.current.z);
        }
        for (const auto& e:edges) if (e.ambiguous) {
            const auto a=nodes[e.a].tag,b=nodes[e.b].tag;
            fprintf(out.file,"ambiguous %d %d %d %d\n",a.domain,a.index,b.domain,b.index);
        }
        out.finish();
        accepted=restored=0;
        nodes.clear();
        edges.clear();
    }
};
}
