// VelaCFD - GPU-native finite-volume CFD
// SPDX-License-Identifier: LicenseRef-PolyForm-Noncommercial-1.0.0
//
// Device-resident fvc::smooth, fvc::spread, and fvc::sweep parity against
// the reference host FaceCellWave overloads.
#include <algorithm>
#include <cmath>
#include <vector>

#include "test_util.hpp"
#include "vela/fv/fvc_smooth.hpp"
#include "vela/mesh/box_mesh.hpp"
#include "vela/mesh/fv_mesh.hpp"
#include "vela/mesh/geometry.hpp"

using namespace vela;

namespace {

void checkSmoothParity(const PolyMesh& poly, const std::vector<scalar>& init, scalar coeff) {
    FvMesh mesh(poly);
    std::vector<scalar> ref = init;
    fv::fvc::smooth(poly, ref, coeff);

    Array<scalar> dev(init);
    fv::fvc::smooth(mesh, dev, coeff);
    const std::vector<scalar> got = dev.toHost();

    CHECK(got.size() == ref.size());
    const double maxRatio = 1.0 + double(coeff);
    const double tolRatio = 1.0101 * maxRatio;
    for (label f = 0; f < poly.nInternalFaces(); ++f) {
        const double o = double(got[poly.owner[f]]);
        const double n = double(got[poly.neighbour[f]]);
        if (o > 1e-300 && n > 1e-300) {
            CHECK(o <= tolRatio * n);
            CHECK(n <= tolRatio * o);
        }
    }
    // Propagation tolerance in FaceCellWave is 1%; with multiple competing
    // wavefronts, visiting order can differ by at most a small factor around 1%.
    for (std::size_t i = 0; i < ref.size(); ++i) {
        const double r = double(ref[i]);
        const double g = double(got[i]);
        const double rel = std::abs(g - r) / std::max(1e-30, std::abs(r));
        CHECK(rel <= 0.02);
    }
}

void testSmooth() {
    // 1. Steep 1D spike (exact multi-hop propagation, > 80 hops at coeff 0.05).
    {
        PolyMesh poly = makeBoxMesh(100, 1, 1);
        std::vector<scalar> init(static_cast<std::size_t>(poly.nCells), scalar(1));
        init[0] = scalar(1e5);
        checkSmoothParity(poly, init, scalar(0.05));
        checkSmoothParity(poly, init, scalar(0.25));
    }
    // 2. 3D mesh with multiple competing peaks and zero cells.
    {
        PolyMesh poly = makeBoxMesh(12, 10, 8);
        std::vector<scalar> init(static_cast<std::size_t>(poly.nCells), scalar(10));
        init[0] = scalar(1e6);
        init[static_cast<std::size_t>(poly.nCells - 1)] = scalar(5e5);
        init[static_cast<std::size_t>(poly.nCells / 2)] = scalar(2e6);
        init[7] = scalar(0);
        checkSmoothParity(poly, init, scalar(0.05));
    }
    // 3. Already smooth field (early exit).
    {
        PolyMesh poly = makeBoxMesh(6, 6, 4);
        std::vector<scalar> init(static_cast<std::size_t>(poly.nCells), scalar(42));
        checkSmoothParity(poly, init, scalar(0.05));
    }
}

void testSpreadAndSweep() {
    PolyMesh poly = makeBoxMesh(16, 10, 8);
    const MeshGeometry geom = computeGeometry(poly);
    FvMesh mesh(poly);
    const label nc = poly.nCells;

    std::vector<scalar> alpha(static_cast<std::size_t>(nc), scalar(0));
    std::vector<scalar> init(static_cast<std::size_t>(nc), scalar(10));
    for (label c = 0; c < nc; ++c) {
        const Vec3 p = geom.cellCentres[c];
        if (p.z < scalar(0.45) + scalar(0.08) * std::sin(double(p.x) * 6.28318)) {
            alpha[c] = scalar(1);
            init[c] = scalar(100 + 50 * double(p.x));
        } else {
            init[c] = scalar(10 + 5 * double(p.y));
        }
    }

    // Spread: 1 layer and 3 layers.
    for (const label nLayers : {1, 3}) {
        std::vector<scalar> ref = init;
        fv::fvc::spread(poly, ref, alpha, nLayers, scalar(0.2));

        Array<scalar> devField(init);
        Array<scalar> devAlpha(alpha);
        fv::fvc::spread(mesh, devField, devAlpha, nLayers, scalar(0.2));
        const std::vector<scalar> got = devField.toHost();

        for (std::size_t i = 0; i < ref.size(); ++i) {
            const double rel = std::abs(double(got[i]) - double(ref[i])) / std::max(1e-30, std::abs(double(ref[i])));
            CHECK(rel <= 0.02);
        }
    }

    // Sweep: 1 layer and 5 layers (exact HydroFoil interFoam setting).
    for (const label nLayers : {1, 5}) {
        std::vector<scalar> ref = init;
        fv::fvc::sweep(poly, geom, ref, alpha, nLayers, scalar(0.2));

        Array<scalar> devField(init);
        Array<scalar> devAlpha(alpha);
        fv::fvc::sweep(mesh, devField, devAlpha, nLayers, scalar(0.2));
        const std::vector<scalar> got = devField.toHost();

        for (std::size_t i = 0; i < ref.size(); ++i) {
            CHECK_NEAR(got[i], ref[i], vela::test::tol(1e-10, 1e-4) * std::max(1.0, std::abs(double(ref[i]))));
        }
    }
}

void run() {
    testSmooth();
    testSpreadAndSweep();
}

}  // namespace

VELA_TEST_MAIN(run)
