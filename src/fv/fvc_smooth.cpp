// VelaCFD - GPU-native finite-volume CFD
// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
//
// Reciprocal-time-step smoothing for local time stepping (OpenFOAM's
// fvc::smooth, fvc::spread and fvc::sweep). They propagate values across
// faces in a face-cell wave whose visiting order fixes the result where an
// update is smaller than the 1% propagation tolerance. The waves run on
// the host in the same order as OpenFOAM's: changed faces in the order
// they changed, each updating its owner then its neighbour; then changed
// cells in order, each updating its faces in cell order (owned faces,
// then neighbour faces, each ascending). All three also run on meshes with
// cyclic and processor patches: as in OpenFOAM, coupled faces start changed
// with their owner's value (smooth: all of them; spread and sweep: those
// across which alpha jumps), and before the first sweep and after each
// cell-to-face sweep the changed faces of each cyclic's other half (patch
// after patch), then of each processor patch's neighbour, are merged into
// the faces they match; the loop ends when no rank has a changed cell or
// face. cyclicAMI pairs (given the mesh's couplings) follow v1912's
// handleAMICyclicPatches after the cyclics: not coupled faces, so they do
// not start changed, and each face combines all the faces it overlaps.
#include "vela/fv/fvc_smooth.hpp"

#include <cmath>
#include <stdexcept>
#include <utility>

#include "vela/core/exec.hpp"
#include "vela/parallel/comm.hpp"

namespace vela::fv::fvc {

namespace {

constexpr scalar kPropagationTol = scalar(0.01);
constexpr double kSmall = 1e-15, kVSmall = 1e-300, kGreat = 1e15;

// One value per cell or face (smoothData).
struct SmoothInfo {
    double value = -kGreat;
    bool valid() const { return value > -kSmall; }
    bool equal(const SmoothInfo& o) const { return value == o.value; }
    // Takes the neighbour's value divided by scale if it is more than
    // (1 + tol) scale times larger, or if this one is unset.
    bool update(const SmoothInfo& n, double scale, double tol) {
        if (!valid() || value < kVSmall) {
            value = n.value / scale;
            return true;
        }
        if (n.value > (1 + tol) * scale * value) {
            value = n.value / scale;
            return true;
        }
        return false;
    }
    // Message layout across processor patches; leaving or entering the
    // domain changes nothing (smoothData).
    static constexpr std::size_t kDoubles = 1;
    void pack(double* d) const { d[0] = value; }
    void unpack(const double* d) { value = d[0]; }
    void leaveDomain(const Vec3&) {}
    void enterDomain(const Vec3&) {}
    void transform(const Tensor&) {}
};

// A value and the face centre it came from (sweepData).
struct SweepInfo {
    double value = -kGreat;
    Vec3 origin{kGreat, kGreat, kGreat};
    bool valid() const { return value > -kSmall; }
    // Equal when the origins are (sweepData::operator== ignores the value),
    // so information from the same origin never replaces the current one.
    bool equal(const SweepInfo& o) const {
        return origin.x == o.origin.x && origin.y == o.origin.y && origin.z == o.origin.z;
    }
    // Takes the neighbour's information when this one is unset, when it is
    // at its own origin and the neighbour's value is larger, or when the
    // neighbour's origin is nearer.
    bool update(const SweepInfo& n, const Vec3& position) {
        if (!valid()) {
            *this = n;
            return true;
        }
        const Vec3 d = position - origin;
        const double myDist2 = double(dot(d, d));
        if (myDist2 < kSmall) {
            if (n.value > value) {
                *this = n;
                return true;
            }
            return false;
        }
        const Vec3 dn = position - n.origin;
        if (double(dot(dn, dn)) < myDist2) {
            *this = n;
            return true;
        }
        return false;
    }
    // Across a coupling the origin travels relative to the face it leaves
    // by and is made absolute again at the face it enters by (sweepData),
    // which carries it across translational cyclics.
    static constexpr std::size_t kDoubles = 4;
    void pack(double* d) const {
        d[0] = value;
        d[1] = double(origin.x);
        d[2] = double(origin.y);
        d[3] = double(origin.z);
    }
    void unpack(const double* d) {
        value = d[0];
        origin = Vec3{scalar(d[1]), scalar(d[2]), scalar(d[3])};
    }
    void leaveDomain(const Vec3& faceCentre) { origin -= faceCentre; }
    void enterDomain(const Vec3& faceCentre) { origin += faceCentre; }
    void transform(const Tensor& R) { origin = dot(R, origin); }
};

// Cell -> face lists in OpenFOAM's cell order.
std::vector<std::vector<label>> cellFaces(const PolyMesh& m) {
    std::vector<std::vector<label>> cf(static_cast<std::size_t>(m.nCells));
    for (label f = 0; f < m.nFaces(); ++f) cf[m.owner[f]].push_back(f);
    for (label f = 0; f < m.nInternalFaces(); ++f) cf[m.neighbour[f]].push_back(f);
    return cf;
}

void checkUncoupled(const PolyMesh& m) {
    for (const auto& p : m.patches) {
        if (p.type == "cyclic" || p.type == "cyclicAMI" || p.type == "cyclicACMI" || p.type == "cyclicPeriodicAMI" ||
            p.type == "processor" || p.type == "processorCyclic")
            throw std::runtime_error("local time stepping with coupled patches (" + p.name + ") is not supported yet");
    }
}

// FaceCellWave: Info holds the per-element state; cellUpdate/faceUpdate
// apply the element's update rule.
// No coupled patches.
struct NoCoupling {
    bool global = false;
    template <class Info, class Merge, class FaceUpdate>
    void exchange(std::vector<Info>&, const std::vector<Info>&, const std::vector<char>&, Merge, FaceUpdate) const {}
};

template <class Info, class CellUpdate, class FaceUpdate, class Coupling = NoCoupling>
void wave(const PolyMesh& m, const std::vector<std::vector<label>>& cf, std::vector<Info>& cells,
          std::vector<Info>& faces, const std::vector<label>& changedFaces, const std::vector<Info>& changedInfo,
          label maxIter, CellUpdate cellUpdate, FaceUpdate faceUpdate, const Coupling& coupling = Coupling{}) {
    const label nf = m.nFaces(), nc = m.nCells, ni = m.nInternalFaces();
    std::vector<char> faceChanged(static_cast<std::size_t>(nf), 0), cellChanged(static_cast<std::size_t>(nc), 0);
    std::vector<label> fList, cList;
    for (std::size_t i = 0; i < changedFaces.size(); ++i) {
        const label f = changedFaces[i];
        faces[f] = changedInfo[i];
        faceChanged[f] = 1;
        fList.push_back(f);
    }
    // mergeFaceInfo: a face takes information from the face it is coupled to.
    const auto merge = [&](label f, const Info& info) {
        if (!faces[f].equal(info) && faceUpdate(faces[f], f, info) && !faceChanged[f]) {
            faceChanged[f] = 1;
            fList.push_back(f);
        }
    };
    const auto total = [&](std::size_t n) {
        return coupling.global ? parallel::sum(static_cast<long long>(n)) : static_cast<long long>(n);
    };
    coupling.exchange(faces, cells, faceChanged, merge, faceUpdate);
    for (label iter = 0; iter < maxIter; ++iter) {
        // faceToCell
        for (const label f : fList) {
            const Info info = faces[f];
            const label cells2[2] = {m.owner[f], f < ni ? m.neighbour[f] : -1};
            for (const label c : cells2) {
                if (c < 0) continue;
                if (!cells[c].equal(info) && cellUpdate(cells[c], c, info)) {
                    if (!cellChanged[c]) {
                        cellChanged[c] = 1;
                        cList.push_back(c);
                    }
                }
            }
            faceChanged[f] = 0;
        }
        fList.clear();
        if (total(cList.size()) == 0) break;
        // cellToFace
        for (const label c : cList) {
            const Info info = cells[c];
            for (const label f : cf[c]) {
                if (!faces[f].equal(info) && faceUpdate(faces[f], f, info)) {
                    if (!faceChanged[f]) {
                        faceChanged[f] = 1;
                        fList.push_back(f);
                    }
                }
            }
            cellChanged[c] = 0;
        }
        cList.clear();
        coupling.exchange(faces, cells, faceChanged, merge, faceUpdate);
        if (total(fList.size()) == 0) break;
    }
}

// Cyclic halves (patch after patch, each taking the changed faces of its
// other half) and processor patches (all ranks send the changed faces of
// every processor patch, then merge what they receive patch after patch).
// Each piece of information leaves the domain at the face it was sent from
// and enters at the face it arrives on (face centres fc; only sweepData
// uses them). Only parallel (untransformed) couplings: rotational ones are
// refused by the callers that carry positions.
struct Coupling {
    struct Cyclic {
        label start = 0, size = 0, nbrStart = 0;
    };
    std::vector<Cyclic> cyclics;
    // cyclicAMI halves in patch order (FaceCellWave::handleAMICyclicPatches).
    struct Ami {
        label start = 0, size = 0, nbrStart = 0, nbrSize = 0;
        label ghostStart = 0;       // first ghost of the patch in couplings
        label ownerStart = 0;       // first face of the pair's owner half
        bool moveOut = false;       // the neighbour half is transformed or separated
        bool moveIn = false;        // this half is
        const Tensor* R = nullptr;  // rotation (neighbour -> this side), or none
        // A pair split between processes: the faces each local face
        // overlaps, numbered over every process's faces of the other half.
        const Couplings::SplitAmi* split = nullptr;
        bool isA = false;     // this half is the split pair's patchA
        label first = 0;      // position of this half's first local face in the split lists
        label nbrOffset = 0;  // subtracted from a donor face to index the gathered other half
    };
    std::vector<Ami> amis;
    const Couplings* couplings = nullptr;
    const label* owner = nullptr;  // the mesh's face owners
    label m_owner(label f) const { return owner[f]; }
    const std::vector<parallel::ProcessorPatch>* procs = nullptr;
    const Vec3* fc = nullptr;
    bool global = false;
    template <class Info, class Merge, class FaceUpdate>
    void exchange(std::vector<Info>& faces, const std::vector<Info>& cells, const std::vector<char>& changed,
                  Merge merge, FaceUpdate faceUpdate) const {
        static const Vec3 zero{};
        const auto centre = [&](label f) -> const Vec3& { return fc ? fc[f] : zero; };
        for (const Cyclic& c : cyclics) {
            std::vector<std::pair<label, Info>> recv;
            for (label k = 0; k < c.size; ++k)
                if (changed[c.nbrStart + k]) recv.emplace_back(k, faces[c.nbrStart + k]);
            for (auto& r : recv) {
                r.second.leaveDomain(centre(c.nbrStart + r.first));
                r.second.enterDomain(centre(c.start + r.first));
                merge(c.start + r.first, r.second);
            }
        }
        // cyclicAMI, as v1912: every face of the other half is sent (changed
        // or not). Leaving the domain changes that half's own face
        // information in place (v1912 sends a slice of it). Each face
        // combines the valid information of the faces it overlaps, in AMI
        // order, with a face update at the face of the same index on the
        // pair's owner half (v1912 names the owner's face on both halves);
        // faces below lowWeightCorrection take their own cell's information.
        // cyclicACMI faces without overlap receive nothing; a pair split
        // between processes first gathers the other half's faces from every
        // process (in process order; collective).
        for (const Ami& a : amis) {
            if (a.moveOut)
                for (label k = 0; k < a.nbrSize; ++k) faces[a.nbrStart + k].leaveDomain(centre(a.nbrStart + k));
            std::vector<Info> recv(static_cast<std::size_t>(a.size));
            const Couplings& cpl = *couplings;
            if (a.split) {
                std::vector<Info> local(faces.begin() + a.nbrStart, faces.begin() + a.nbrStart + a.nbrSize);
                const std::vector<Info> other = parallel::allGathervOf(local);
                const Couplings::SplitAmi& sp = *a.split;
                for (label i = 0; i < a.size; ++i) {
                    const label q = a.first + i;
                    Info& x = recv[static_cast<std::size_t>(i)];
                    if (sp.ownCell[q]) {
                        x = cells[m_owner(a.start + i)];
                        continue;
                    }
                    for (label k = sp.donorOffsets[q]; k < sp.donorOffsets[q + 1]; ++k) {
                        const Info& y = other[static_cast<std::size_t>(sp.donorFaces[k] - a.nbrOffset)];
                        if (y.valid()) faceUpdate(x, a.ownerStart + i, y);
                    }
                }
            }
            for (label i = 0; !a.split && i < a.size; ++i) {
                const label g = a.ghostStart + i;
                const label k0 = cpl.donorOffsets[g], k1 = cpl.donorOffsets[g + 1];
                Info& x = recv[static_cast<std::size_t>(i)];
                if (k1 - k0 == 1 && cpl.donorFaces[k0] < 0) {
                    if (cpl.donorWeights[k0] != 0) x = cells[cpl.donorCells[k0]];
                    continue;
                }
                for (label k = k0; k < k1; ++k) {
                    const Info& y = faces[cpl.donorFaces[k]];
                    if (y.valid()) faceUpdate(x, a.ownerStart + i, y);
                }
            }
            for (label i = 0; i < a.size; ++i) {
                Info& r = recv[static_cast<std::size_t>(i)];
                if (a.R) r.transform(*a.R);
                if (a.moveIn) r.enterDomain(centre(a.start + i));
                if (r.valid()) merge(a.start + i, r);
            }
        }
        if (!procs || procs->empty()) return;
        // Per face: a flag (1 where it changed) and the information.
        constexpr int kTag = 7300;
        constexpr std::size_t w = 1 + Info::kDoubles;
        std::vector<std::vector<double>> out(procs->size()), in(procs->size());
        parallel::Exchange ex;
        for (std::size_t i = 0; i < procs->size(); ++i) {
            const parallel::ProcessorPatch& p = (*procs)[i];
            out[i].assign(w * static_cast<std::size_t>(p.size), 0.0);
            in[i].assign(w * static_cast<std::size_t>(p.size), 0.0);
            for (label k = 0; k < p.size; ++k) {
                if (!changed[p.start + k]) continue;
                Info info = faces[p.start + k];
                info.leaveDomain(centre(p.start + k));
                out[i][w * k] = 1;
                info.pack(&out[i][w * k + 1]);
            }
            ex.receive(p.neighbProcNo, kTag + p.tag, in[i].data(), in[i].size() * sizeof(double));
        }
        for (std::size_t i = 0; i < procs->size(); ++i) {
            const parallel::ProcessorPatch& p = (*procs)[i];
            ex.send(p.neighbProcNo, kTag + p.tag, out[i].data(), out[i].size() * sizeof(double));
        }
        ex.waitAll();
        for (std::size_t i = 0; i < procs->size(); ++i) {
            const parallel::ProcessorPatch& p = (*procs)[i];
            for (label k = 0; k < p.size; ++k) {
                if (in[i][w * k] == 0) continue;
                Info info;
                info.unpack(&in[i][w * k + 1]);
                info.enterDomain(centre(p.start + k));
                merge(p.start + k, info);
            }
        }
    }
};

bool isProcessorType(const std::string& t) { return t == "processor" || t == "processorCyclic"; }
// polyPatch::coupled(): cyclicAMI is not (v1912), so its faces do not start
// changed; they only pass on what their cells give them.
bool isCoupled(const std::string& t) { return t == "cyclic" || isProcessorType(t); }

// The cyclic, cyclicAMI (also ACMI and periodic, split between processes or
// not) halves and processor patches of the mesh (AMI needs the couplings).
Coupling makeCoupling(const PolyMesh& m, const std::vector<parallel::ProcessorPatch>& procs,
                      const Couplings* couplings) {
    Coupling cp;
    cp.procs = &procs;
    cp.couplings = couplings;
    cp.owner = m.owner.data();
    cp.global = parallel::nRanks() > 1;
    label nProc = 0;
    for (const auto& p : m.patches) {
        if (isProcessorType(p.type)) {
            ++nProc;
        } else if (p.type == "cyclic") {
            label nbr = -1;
            for (std::size_t j = 0; j < m.patches.size(); ++j)
                if (m.patches[j].name == p.coupling.neighbourPatch) nbr = static_cast<label>(j);
            if (nbr < 0) throw std::runtime_error("smooth: cyclic " + p.name + " has no neighbour patch");
            cp.cyclics.push_back({p.start, p.size, m.patches[static_cast<std::size_t>(nbr)].start});
        } else if ((p.type == "cyclicAMI" || p.type == "cyclicACMI" || p.type == "cyclicPeriodicAMI") && couplings) {
            const std::size_t pi = static_cast<std::size_t>(&p - m.patches.data());
            const Couplings::SplitAmi* split = nullptr;
            for (const auto& sp : couplings->splitAmi)
                if (sp.patchA == static_cast<label>(pi) || sp.patchB == static_cast<label>(pi)) split = &sp;
            label nbr = -1;
            for (std::size_t j = 0; j < m.patches.size(); ++j)
                if (m.patches[j].name == p.coupling.neighbourPatch) nbr = static_cast<label>(j);
            if (nbr < 0) throw std::runtime_error("smooth: " + p.type + " " + p.name + " has no neighbour patch");
            const Patch& nb = m.patches[static_cast<std::size_t>(nbr)];
            const auto moves = [](const Patch& q) {
                return q.coupling.transform == "rotational" || q.coupling.transform == "translational";
            };
            Coupling::Ami a;
            a.start = p.start;
            a.size = p.size;
            a.nbrStart = nb.start;
            a.nbrSize = nb.size;
            a.ghostStart = couplings->patchGhostStart[pi];
            a.ownerStart = static_cast<label>(pi) < nbr ? p.start : nb.start;
            a.moveOut = moves(nb);
            a.moveIn = moves(p);
            if (p.size > 0 && a.ghostStart >= 0) {
                const label t = couplings->ghostTransform[static_cast<std::size_t>(a.ghostStart)];
                if (t >= 0 && p.coupling.transform == "rotational") a.R = &couplings->transforms[t];
            }
            if (split) {
                a.split = split;
                a.isA = split->patchA == static_cast<label>(pi);
                const int me = parallel::myRank();
                label nA = 0;
                for (label n : split->facesA) nA += n;
                // Local positions: patchA's faces, then patchB's.
                a.first = a.isA ? 0 : split->facesA[static_cast<std::size_t>(me)];
                a.nbrOffset = a.isA ? nA : 0;
            }
            cp.amis.push_back(a);
        } else if (p.type == "cyclicAMI" || p.type == "cyclicACMI" || p.type == "cyclicPeriodicAMI") {
            throw std::runtime_error("local time stepping with coupled patches (" + p.name + ") is not supported yet");
        }
    }
    if (nProc != static_cast<label>(procs.size()))
        throw std::runtime_error("smooth: the processor patches of the mesh were not given");
    return cp;
}

// The value of the cell on the other side of each coupled boundary face
// (patchNeighbourField), per boundary face; 0 on uncoupled faces.
std::vector<scalar> neighbourValues(const PolyMesh& m, const Coupling& cp, const std::vector<scalar>& v) {
    const label ni = m.nInternalFaces();
    std::vector<scalar> out(static_cast<std::size_t>(m.nFaces() - ni), scalar(0));
    for (const auto& c : cp.cyclics)
        for (label k = 0; k < c.size; ++k) out[c.start + k - ni] = v[m.owner[c.nbrStart + k]];
    if (!cp.procs || cp.procs->empty()) return out;
    constexpr int kTag = 7400;
    const auto& procs = *cp.procs;
    std::vector<std::vector<double>> snd(procs.size()), rcv(procs.size());
    parallel::Exchange ex;
    for (std::size_t i = 0; i < procs.size(); ++i) {
        const parallel::ProcessorPatch& p = procs[i];
        snd[i].resize(static_cast<std::size_t>(p.size));
        rcv[i].resize(static_cast<std::size_t>(p.size));
        for (label k = 0; k < p.size; ++k) snd[i][k] = double(v[m.owner[p.start + k]]);
        ex.receive(p.neighbProcNo, kTag + p.tag, rcv[i].data(), rcv[i].size() * sizeof(double));
    }
    for (std::size_t i = 0; i < procs.size(); ++i) {
        const parallel::ProcessorPatch& p = procs[i];
        ex.send(p.neighbProcNo, kTag + p.tag, snd[i].data(), snd[i].size() * sizeof(double));
    }
    ex.waitAll();
    for (std::size_t i = 0; i < procs.size(); ++i) {
        const parallel::ProcessorPatch& p = procs[i];
        for (label k = 0; k < p.size; ++k) out[p.start + k - ni] = static_cast<scalar>(rcv[i][k]);
    }
    return out;
}

}  // namespace

void smooth(const PolyMesh& m, std::vector<scalar>& field, scalar coeff) {
    checkUncoupled(m);
    smooth(m, field, coeff, {}, nullptr);
}

void smooth(const PolyMesh& m, std::vector<scalar>& field, scalar coeff,
            const std::vector<parallel::ProcessorPatch>& procs, const Couplings* couplings) {
    const Coupling cp = makeCoupling(m, procs, couplings);
    const double maxRatio = 1 + double(coeff);
    std::vector<label> changed;
    std::vector<SmoothInfo> info;
    for (label f = 0; f < m.nInternalFaces(); ++f) {
        const double o = field[m.owner[f]], n = field[m.neighbour[f]];
        if (o > maxRatio * n) {
            changed.push_back(f);
            info.push_back({o});
        } else if (n > maxRatio * o) {
            changed.push_back(f);
            info.push_back({n});
        }
    }
    // Every face of a coupled patch, with its owner's value.
    for (const auto& p : m.patches) {
        if (!isCoupled(p.type)) continue;
        for (label k = 0; k < p.size; ++k) {
            changed.push_back(p.start + k);
            info.push_back({double(field[m.owner[p.start + k]])});
        }
    }
    std::vector<SmoothInfo> cells(field.size()), faces(static_cast<std::size_t>(m.nFaces()));
    for (std::size_t c = 0; c < field.size(); ++c) cells[c].value = field[c];
    const auto cf = cellFaces(m);
    const double tol = kPropagationTol;
    label maxIter = m.nCells;
    if (cp.global) maxIter = static_cast<label>(parallel::sum(static_cast<long long>(m.nCells)));
    wave(
        m, cf, cells, faces, changed, info, maxIter,
        [&](SmoothInfo& c, label, const SmoothInfo& n) { return c.update(n, maxRatio, tol); },
        [&](SmoothInfo& f, label, const SmoothInfo& n) { return f.update(n, 1.0, tol); }, cp);
    for (std::size_t c = 0; c < field.size(); ++c) field[c] = static_cast<scalar>(cells[c].value);
}

void spread(const PolyMesh& m, std::vector<scalar>& field, const std::vector<scalar>& alpha, label nLayers,
            scalar alphaDiff) {
    checkUncoupled(m);
    spread(m, field, alpha, nLayers, alphaDiff, {}, nullptr);
}

void spread(const PolyMesh& m, std::vector<scalar>& field, const std::vector<scalar>& alpha, label nLayers,
            scalar alphaDiff, const std::vector<parallel::ProcessorPatch>& procs, const Couplings* couplings) {
    const Coupling cp = makeCoupling(m, procs, couplings);
    std::vector<label> changed;
    std::vector<SmoothInfo> info;
    for (label f = 0; f < m.nInternalFaces(); ++f) {
        const label o = m.owner[f], n = m.neighbour[f];
        if (std::abs(alpha[o] - alpha[n]) > alphaDiff) {
            changed.push_back(f);
            info.push_back({double(field[o] > field[n] ? field[o] : field[n])});
        }
    }
    // Coupled faces across which alpha jumps, with the owner's value.
    const std::vector<scalar> an = neighbourValues(m, cp, alpha);
    for (const auto& p : m.patches) {
        if (!isCoupled(p.type)) continue;
        for (label k = 0; k < p.size; ++k) {
            const label f = p.start + k;
            if (std::abs(alpha[m.owner[f]] - an[f - m.nInternalFaces()]) > alphaDiff) {
                changed.push_back(f);
                info.push_back({double(field[m.owner[f]])});
            }
        }
    }
    std::vector<SmoothInfo> cells(field.size()), faces(static_cast<std::size_t>(m.nFaces()));
    for (std::size_t c = 0; c < field.size(); ++c) cells[c].value = field[c];
    const auto cf = cellFaces(m);
    const double tol = kPropagationTol;
    wave(
        m, cf, cells, faces, changed, info, nLayers,
        [&](SmoothInfo& c, label, const SmoothInfo& n) { return c.update(n, 1.0, tol); },
        [&](SmoothInfo& f, label, const SmoothInfo& n) { return f.update(n, 1.0, tol); }, cp);
    for (std::size_t c = 0; c < field.size(); ++c) field[c] = static_cast<scalar>(cells[c].value);
}

void sweep(const PolyMesh& m, const MeshGeometry& g, std::vector<scalar>& field, const std::vector<scalar>& alpha,
           label nLayers, scalar alphaDiff) {
    checkUncoupled(m);
    sweep(m, g, field, alpha, nLayers, alphaDiff, {}, nullptr);
}

void sweep(const PolyMesh& m, const MeshGeometry& g, std::vector<scalar>& field, const std::vector<scalar>& alpha,
           label nLayers, scalar alphaDiff, const std::vector<parallel::ProcessorPatch>& procs,
           const Couplings* couplings) {
    // The origins would need the coupling's rotation (sweepData::transform).
    for (const auto& p : m.patches) {
        if (p.type == "cyclic" && p.coupling.transform == "rotational")
            throw std::runtime_error("local time stepping with nAlphaSweepIter across the rotational cyclic " + p.name +
                                     " is not supported yet");
    }
    Coupling cp = makeCoupling(m, procs, couplings);
    cp.fc = g.faceCentres.data();
    std::vector<label> changed;
    std::vector<SweepInfo> info;
    for (label f = 0; f < m.nInternalFaces(); ++f) {
        const label o = m.owner[f], n = m.neighbour[f];
        if (std::abs(alpha[o] - alpha[n]) > alphaDiff) {
            changed.push_back(f);
            info.push_back({double(field[o] > field[n] ? field[o] : field[n]), g.faceCentres[f]});
        }
    }
    const std::vector<scalar> an = neighbourValues(m, cp, alpha);
    for (const auto& p : m.patches) {
        if (!isCoupled(p.type)) continue;
        for (label k = 0; k < p.size; ++k) {
            const label f = p.start + k;
            if (std::abs(alpha[m.owner[f]] - an[f - m.nInternalFaces()]) > alphaDiff) {
                changed.push_back(f);
                info.push_back({double(field[m.owner[f]]), g.faceCentres[f]});
            }
        }
    }
    std::vector<SweepInfo> cells(field.size()), faces(static_cast<std::size_t>(m.nFaces()));
    const auto cf = cellFaces(m);
    wave(
        m, cf, cells, faces, changed, info, nLayers,
        [&](SweepInfo& c, label ci, const SweepInfo& n) { return c.update(n, g.cellCentres[ci]); },
        [&](SweepInfo& f, label fi, const SweepInfo& n) { return f.update(n, g.faceCentres[fi]); }, cp);
    for (std::size_t c = 0; c < field.size(); ++c) {
        if (cells[c].valid() && cells[c].value > field[c]) field[c] = static_cast<scalar>(cells[c].value);
    }
}

// ---------------------------------------------------------------------------
// Device-resident (CUDA / OpenMP) overloads for uncoupled meshes (nGhosts == 0).
// ---------------------------------------------------------------------------

void smooth(const FvMesh& mesh, Array<scalar>& field, scalar coeff) {
    if (mesh.nGhosts() > 0)
        throw std::runtime_error("fvc::smooth(FvMesh): coupled patches (nGhosts > 0) require the host overload");
    const FvMeshView m = mesh.view();
    const label nc = m.nCells;
    const label nInt = m.nInternalFaces;
    if (coeff >= scalar(1) || nc <= 1 || nInt <= 0) return;

    const double maxRatio = 1.0 + double(coeff);
    const double invMaxRatio = 1.0 / maxRatio;
    const double threshRatio = (1.0 + double(kPropagationTol)) * maxRatio;
    const double small = kSmall;
    const double vSmall = kVSmall;
    const double great = kGreat;

    Array<scalar> scratch(nc);
    Array<int> changedDev(1);
    scalar* src = field.data();
    scalar* dst = scratch.data();
    int* chg = changedDev.data();

    const auto runStep = [&](const scalar* in, scalar* out, bool trackChanged) {
        if (trackChanged) {
            parallel_for(1, VELA_LAMBDA(label) { chg[0] = 0; });
            parallel_for(
                nc, VELA_LAMBDA(label c) {
                    const double vc = double(in[c]);
                    double best = -great;
                    for (label j = m.cellFaceOffsets[c]; j < m.cellFaceOffsets[c + 1]; ++j) {
                        const label f = m.cellFaces[j];
                        if (f >= nInt) continue;
                        const label nbr = m.otherCell(c, f);
                        const double vn = double(in[nbr]);
                        if (vn > best) best = vn;
                    }
                    double vnew = vc;
                    bool upd = false;
                    if (best > -small) {
                        if (vc <= -small || vc < vSmall) {
                            if (best > maxRatio * vc && best > vSmall) {
                                vnew = best * invMaxRatio;
                                upd = true;
                            }
                        } else if (best > threshRatio * vc) {
                            vnew = best * invMaxRatio;
                            upd = true;
                        }
                    }
                    out[c] = static_cast<scalar>(vnew);
                    if (upd) {
#if !defined(VELA_ENABLE_CUDA) && defined(_OPENMP)
#pragma omp atomic write
#endif
                        chg[0] = 1;
                    }
                });
        } else {
            parallel_for(
                nc, VELA_LAMBDA(label c) {
                    const double vc = double(in[c]);
                    double best = -great;
                    for (label j = m.cellFaceOffsets[c]; j < m.cellFaceOffsets[c + 1]; ++j) {
                        const label f = m.cellFaces[j];
                        if (f >= nInt) continue;
                        const label nbr = m.otherCell(c, f);
                        const double vn = double(in[nbr]);
                        if (vn > best) best = vn;
                    }
                    double vnew = vc;
                    if (best > -small) {
                        if (vc <= -small || vc < vSmall) {
                            if (best > maxRatio * vc && best > vSmall) vnew = best * invMaxRatio;
                        } else if (best > threshRatio * vc) {
                            vnew = best * invMaxRatio;
                        }
                    }
                    out[c] = static_cast<scalar>(vnew);
                });
        }
    };

    // Check convergence at the end of geometrically growing batches (2, 4, 8, ...)
    // so small meshes exit quickly while large 200+ hop meshes avoid per-iteration
    // host synchronization.
    label iter = 0;
    label batch = 2;
    while (iter < nc) {
        const label b = (iter + batch <= nc) ? batch : (nc - iter);
        for (label k = 0; k < b; ++k) {
            runStep(src, dst, k + 1 == b);
            std::swap(src, dst);
        }
        iter += b;
        int hostChanged = 0;
        mem::copyBackendToHost(&hostChanged, chg, sizeof(int));
        if (hostChanged == 0) break;
        if (batch < 8) batch *= 2;
    }
    if (src != field.data()) {
        mem::copyBackendToBackend(field.data(), src, sizeof(scalar) * static_cast<std::size_t>(nc));
    }
}

void spread(const FvMesh& mesh, Array<scalar>& field, const Array<scalar>& alpha, label nLayers, scalar alphaDiff) {
    if (mesh.nGhosts() > 0)
        throw std::runtime_error("fvc::spread(FvMesh): coupled patches (nGhosts > 0) require the host overload");
    const FvMeshView m = mesh.view();
    const label nc = m.nCells;
    const label nInt = m.nInternalFaces;
    if (nLayers <= 0 || nc <= 0 || nInt <= 0) return;

    const double tolScale = 1.0 + double(kPropagationTol);
    const double small = kSmall;
    const double vSmall = kVSmall;
    const double great = kGreat;

    Array<double> faceVal(nInt);
    Array<unsigned char> faceAct(nInt);
    Array<unsigned char> cellAct(nc);

    scalar* cv = field.data();
    const scalar* a = alpha.data();
    double* fv = faceVal.data();
    unsigned char* fAct = faceAct.data();
    unsigned char* cAct = cellAct.data();

    // Seed internal faces where alpha jumps by more than alphaDiff.
    parallel_for(
        nInt, VELA_LAMBDA(label f) {
            const label o = m.owner[f], n = m.neighbour[f];
            const scalar da = a[o] - a[n];
            if ((da < 0 ? -da : da) > alphaDiff) {
                const scalar fo = cv[o], fn = cv[n];
                fv[f] = double(fo > fn ? fo : fn);
                fAct[f] = 1;
            } else {
                fv[f] = -great;
                fAct[f] = 0;
            }
        });

    for (label iter = 0; iter < nLayers; ++iter) {
        // faceToCell
        parallel_for(
            nc, VELA_LAMBDA(label c) {
                double best = -great;
                for (label j = m.cellFaceOffsets[c]; j < m.cellFaceOffsets[c + 1]; ++j) {
                    const label f = m.cellFaces[j];
                    if (f >= nInt || fAct[f] == 0) continue;
                    const double vf = fv[f];
                    if (vf > best) best = vf;
                }
                const double vc = double(cv[c]);
                bool upd = false;
                if (best > -small) {
                    if (vc <= -small || vc < vSmall || best > tolScale * vc) {
                        cv[c] = static_cast<scalar>(best);
                        upd = true;
                    }
                }
                cAct[c] = upd ? 1 : 0;
            });
        if (iter + 1 >= nLayers) break;
        // cellToFace
        parallel_for(
            nInt, VELA_LAMBDA(label f) {
                const label o = m.owner[f], n = m.neighbour[f];
                double best = -great;
                if (cAct[o] != 0) best = double(cv[o]);
                if (cAct[n] != 0) {
                    const double vn = double(cv[n]);
                    if (vn > best) best = vn;
                }
                const double vf = fv[f];
                bool upd = false;
                if (best > -small) {
                    if (vf <= -small || vf < vSmall || best > tolScale * vf) {
                        fv[f] = best;
                        upd = true;
                    }
                }
                fAct[f] = upd ? 1 : 0;
            });
    }
}

void sweep(const FvMesh& mesh, Array<scalar>& field, const Array<scalar>& alpha, label nLayers, scalar alphaDiff) {
    if (mesh.nGhosts() > 0)
        throw std::runtime_error("fvc::sweep(FvMesh): coupled patches (nGhosts > 0) require the host overload");
    const FvMeshView m = mesh.view();
    const label nc = m.nCells;
    const label nInt = m.nInternalFaces;
    if (nLayers <= 0 || nc <= 0 || nInt <= 0) return;

    const double small = kSmall;
    const double great = kGreat;

    Array<double> faceVal(nInt);
    Array<Vec3> faceOrig(nInt);
    Array<unsigned char> faceAct(nInt);
    Array<double> cellVal(nc);
    Array<Vec3> cellOrig(nc);
    Array<unsigned char> cellAct(nc);

    scalar* rd = field.data();
    const scalar* a = alpha.data();
    double* fv = faceVal.data();
    Vec3* fo = faceOrig.data();
    unsigned char* fAct = faceAct.data();
    double* cv = cellVal.data();
    Vec3* co = cellOrig.data();
    unsigned char* cAct = cellAct.data();

    // Seed internal faces across which alpha jumps by more than alphaDiff.
    parallel_for(
        nInt, VELA_LAMBDA(label f) {
            const label o = m.owner[f], n = m.neighbour[f];
            const scalar da = a[o] - a[n];
            if ((da < 0 ? -da : da) > alphaDiff) {
                const scalar r0 = rd[o], r1 = rd[n];
                fv[f] = double(r0 > r1 ? r0 : r1);
                fo[f] = m.Cf[f];
                fAct[f] = 1;
            } else {
                fv[f] = -great;
                fo[f] = Vec3{scalar(great), scalar(great), scalar(great)};
                fAct[f] = 0;
            }
        });
    parallel_for(
        nc, VELA_LAMBDA(label c) {
            cv[c] = -great;
            co[c] = Vec3{scalar(great), scalar(great), scalar(great)};
            cAct[c] = 0;
        });

    for (label iter = 0; iter < nLayers; ++iter) {
        // faceToCell
        parallel_for(
            nc, VELA_LAMBDA(label c) {
                double val = cv[c];
                Vec3 orig = co[c];
                const Vec3 pos = m.C[c];
                bool upd = false;
                for (label j = m.cellFaceOffsets[c]; j < m.cellFaceOffsets[c + 1]; ++j) {
                    const label f = m.cellFaces[j];
                    if (f >= nInt || fAct[f] == 0) continue;
                    const double nval = fv[f];
                    if (nval <= -small) continue;
                    const Vec3 norig = fo[f];
                    if (orig.x == norig.x && orig.y == norig.y && orig.z == norig.z) continue;
                    if (val <= -small) {
                        val = nval;
                        orig = norig;
                        upd = true;
                    } else {
                        const Vec3 d = pos - orig;
                        const double myDist2 = double(dot(d, d));
                        if (myDist2 < small) {
                            if (nval > val) {
                                val = nval;
                                orig = norig;
                                upd = true;
                            }
                        } else {
                            const Vec3 dn = pos - norig;
                            if (double(dot(dn, dn)) < myDist2) {
                                val = nval;
                                orig = norig;
                                upd = true;
                            }
                        }
                    }
                }
                if (upd) {
                    cv[c] = val;
                    co[c] = orig;
                }
                cAct[c] = upd ? 1 : 0;
            });
        if (iter + 1 >= nLayers) break;
        // cellToFace
        parallel_for(
            nInt, VELA_LAMBDA(label f) {
                double val = fv[f];
                Vec3 orig = fo[f];
                const Vec3 pos = m.Cf[f];
                bool upd = false;
                const label cs[2] = {m.owner[f], m.neighbour[f]};
                for (int k = 0; k < 2; ++k) {
                    const label c = cs[k];
                    if (cAct[c] == 0) continue;
                    const double nval = cv[c];
                    if (nval <= -small) continue;
                    const Vec3 norig = co[c];
                    if (orig.x == norig.x && orig.y == norig.y && orig.z == norig.z) continue;
                    if (val <= -small) {
                        val = nval;
                        orig = norig;
                        upd = true;
                    } else {
                        const Vec3 d = pos - orig;
                        const double myDist2 = double(dot(d, d));
                        if (myDist2 < small) {
                            if (nval > val) {
                                val = nval;
                                orig = norig;
                                upd = true;
                            }
                        } else {
                            const Vec3 dn = pos - norig;
                            if (double(dot(dn, dn)) < myDist2) {
                                val = nval;
                                orig = norig;
                                upd = true;
                            }
                        }
                    }
                }
                if (upd) {
                    fv[f] = val;
                    fo[f] = orig;
                }
                fAct[f] = upd ? 1 : 0;
            });
    }

    parallel_for(
        nc, VELA_LAMBDA(label c) {
            if (cv[c] > -small && cv[c] > double(rd[c])) rd[c] = static_cast<scalar>(cv[c]);
        });
}

}  // namespace vela::fv::fvc
