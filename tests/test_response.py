import json
import pathlib
import pickle

import numpy as np
import numpy.testing as npt
import pytest

from daemonflux import Flux
from daemonflux.response import (
    ResponseModel,
    ResponseTable,
    basis_sha256,
    read_response_files,
    write_response_file,
)

HERE = pathlib.Path(__file__).parent
PARAMS = [
    {"name": "pi+_31G", "group": "hadronic", "units": "fractional", "secondary": 211},
    {
        "name": "K-_2P",
        "group": "hadronic",
        "units": "fractional",
        "secondary": -321,
        "transform": "log",
    },
    {
        "name": "p_31G",
        "group": "hadronic",
        "units": "fractional",
        "secondary": 2212,
        "combination": "factor",
    },
    {
        "name": "n_31G",
        "group": "hadronic",
        "units": "fractional",
        "secondary": 2112,
        "combination": "factor",
    },
    {"name": "GSF_p_1", "group": "primary", "units": "sigma"},
]


def _species(rng, n=12, curvature=True):
    x = np.geomspace(1.0, 1e4, n)
    table = {
        "x": x,
        "value": 1e-2 * x ** rng.uniform(-0.2, 0.2),
        "jacobian": rng.uniform(-0.4, 0.4, (len(PARAMS), n)),
    }
    if curvature:
        table["curvature"] = rng.uniform(-0.2, 0.2, (len(PARAMS), n))
    return table


def _profiles(seed=1, names=("site",)):
    rng = np.random.default_rng(seed)
    return {
        name: {
            angle: {s: _species(rng) for s in ("mu+", "mu-", "numu", "antinumu")}
            for angle in ("0.0000", "60.0000")
        }
        for name in names
    }


def _write(tmp_path, name="a.h5", profiles=None, params=PARAMS, **kw):
    meta = {"parameters": params, "dataset_id": name.split(".")[0]}
    meta.update(kw)
    return tmp_path / name, write_response_file(
        tmp_path / name,
        meta,
        profiles or _profiles(),
        covariance=0.01 * np.eye(len(params)),
    )


def _calibration(path, values, cov, names=None):
    names = names or [p["name"] for p in PARAMS]
    cal = {
        "params": {
            n: {"value": v, "number": i} for i, (n, v) in enumerate(zip(names, values))
        },
        "cov_params": names,
        "cov_matrix": cov,
        "basis_sha256": basis_sha256(
            [
                dict(
                    p,
                    combination=p.get("combination", "additive"),
                    transform=p.get("transform", "linear"),
                )
                for p in PARAMS
            ]
        ),
        "calibration_id": "test_20261001a",
    }
    with open(path, "wb") as f:
        pickle.dump(cal, f)
    return path


def test_roundtrip_and_sha(tmp_path):
    path, sha = _write(tmp_path)
    lib = read_response_files([path], {str(path): sha})
    assert lib.names == [p["name"] for p in PARAMS]
    t = lib.profiles["site"]["0.0000"]["mu+"]
    ref = _profiles()["site"]["0.0000"]["mu+"]
    npt.assert_array_equal(t.value, ref["value"])
    npt.assert_array_equal(t.curvature, ref["curvature"])
    with pytest.raises(ValueError, match="sha256"):
        read_response_files([path], {str(path): "0" * 64})


def test_writer_rejects_bad_tables(tmp_path):
    bad = _profiles()
    bad["site"]["0.0000"]["mu+"]["value"][3] = -1
    with pytest.raises(ValueError, match="positive"):
        _write(tmp_path, profiles=bad)
    with pytest.raises(ValueError, match="log transform"):
        _write(tmp_path, params=[dict(PARAMS[4], transform="log")] + PARAMS[:4])


def test_linear_additive_model_is_legacy_formula():
    rng = np.random.default_rng(3)
    params = [
        {"name": f"q{i}", "group": "hadronic", "units": "fractional"} for i in range(4)
    ]
    t = ResponseTable(np.geomspace(1, 100, 8), np.ones(8), rng.normal(size=(4, 8)))
    theta = rng.normal(size=4) * 0.1
    flux, _ = ResponseModel(params).evaluate(t, t.log_x, theta)
    npt.assert_allclose(flux, 1 + theta @ t.jacobian, rtol=1e-14)


def test_model_combination_and_transform():
    rng = np.random.default_rng(4)
    tab = _species(rng)
    t = ResponseTable(tab["x"], tab["value"], tab["jacobian"], tab["curvature"])
    theta = np.array([0.1, -0.5, 0.2, -0.3, 1.5])
    flux, _ = ResponseModel(PARAMS).evaluate(t, t.log_x, theta)
    a = theta.copy()
    a[1] = np.expm1(theta[1])
    J, C = tab["jacobian"], tab["curvature"]
    term = J * a[:, None] + 0.5 * C * a[:, None] ** 2
    expected = tab["value"] * (1 + term[[0, 1, 4]].sum(0)) * (1 + term[2]) * (1 + term[3])
    npt.assert_allclose(flux, expected, rtol=1e-13)


def test_gradient_matches_finite_difference():
    rng = np.random.default_rng(5)
    tab = _species(rng)
    t = ResponseTable(tab["x"], tab["value"], tab["jacobian"], tab["curvature"])
    model = ResponseModel(PARAMS)
    theta = np.array([0.1, -0.5, 0.2, -0.3, 1.5])
    log_e = np.log(np.geomspace(1.3, 9e3, 17))
    _, grad = model.evaluate(t, log_e, theta, gradient=True)
    h = 1e-6
    for i in range(len(PARAMS)):
        up, dn = theta.copy(), theta.copy()
        up[i] += h
        dn[i] -= h
        fd = (model.evaluate(t, log_e, up)[0] - model.evaluate(t, log_e, dn)[0]) / (2 * h)
        npt.assert_allclose(grad[i], fd, rtol=1e-6, atol=1e-12)


def test_cubic_reproduces_nodes(tmp_path):
    rng = np.random.default_rng(6)
    tab = _species(rng)
    t = ResponseTable(tab["x"], tab["value"], tab["jacobian"], interpolation="cubic")
    f0, J, _ = t.interpolate(t.log_x)
    npt.assert_allclose(f0, tab["value"], rtol=1e-12)
    npt.assert_allclose(J, tab["jacobian"], rtol=1e-12, atol=1e-14)


def test_flux_derived_quantities_and_errors(tmp_path):
    a, _ = _write(tmp_path, "a.h5", _profiles(1, ("site_a",)))
    b, _ = _write(tmp_path, "b.h5", _profiles(2, ("site_b",)))
    cov = np.diag([0.01, 0.04, 0.0025, 0.0025, 1.0])
    values = [0.05, -0.2, 0.1, -0.1, 0.5]
    cal = _calibration(tmp_path / "cal.pkl", values, cov)
    flux = Flux(spl_file=[a, b], cal_file=cal, debug=0)
    assert flux.supported_fluxes == ["site_a", "site_b"]
    assert flux.calibration_info["calibration_id"] == "test_20261001a"
    E = np.geomspace(2.0, 5e3, 9)
    for site in ("site_a", "site_b"):
        mp = flux.flux(E, "0.0000", "mu+", exp=site)
        mm = flux.flux(E, "0.0000", "mu-", exp=site)
        npt.assert_allclose(
            flux.flux(E, "0.0000", "muflux", exp=site), mp + mm, rtol=1e-14
        )
        npt.assert_allclose(
            flux.flux(E, "0.0000", "muratio", exp=site), mp / mm, rtol=1e-14
        )
        entry = flux[site]
        for q in ("mu+", "muratio", "numuflux"):
            g = entry.gradient(E, "0.0000", q)
            npt.assert_allclose(
                flux.error(E, "0.0000", q, exp=site),
                np.sqrt(np.einsum("pe,pq,qe->e", g, cov, g)),
                rtol=1e-12,
            )
    # Zenith interpolation still works between tabulated angles.
    mid = flux.flux(E, 30.0, "muflux", exp="site_a")
    assert np.all(np.isfinite(mid)) and mid.shape == E.shape


def test_ratio_error_is_exact_propagation(tmp_path):
    """The ratio gradient equals R * (dlnF+ - dlnF-), so its error is exact."""
    a, _ = _write(tmp_path, "a.h5", _profiles(7, ("s",)))
    cov = np.diag([0.01, 0.04, 0.0025, 0.0025, 1.0])
    flux = Flux(
        spl_file=[a], cal_file=_calibration(tmp_path / "c.pkl", [0.0] * 5, cov), debug=0
    )
    E = np.geomspace(2.0, 5e3, 7)
    e = flux["s"]
    gp, gm = e.gradient(E, "0.0000", "mu+"), e.gradient(E, "0.0000", "mu-")
    fp, fm = flux.flux(E, "0.0000", "mu+"), flux.flux(E, "0.0000", "mu-")
    npt.assert_allclose(
        e.gradient(E, "0.0000", "muratio"), (gp * fm - fp * gm) / fm**2, rtol=1e-12
    )


def test_basis_and_profile_conflicts(tmp_path):
    a, _ = _write(tmp_path, "a.h5", _profiles(1, ("x",)))
    other = [dict(p) for p in PARAMS]
    other[2]["combination"] = "additive"
    b, _ = _write(tmp_path, "b.h5", _profiles(2, ("y",)), params=other)
    with pytest.raises(ValueError, match="basis"):
        Flux(spl_file=[a, b], use_calibration=False, debug=0)
    c, _ = _write(tmp_path, "c.h5", _profiles(3, ("x",)))
    with pytest.raises(ValueError, match="more than one file"):
        Flux(spl_file=[a, c], use_calibration=False, debug=0)


def test_calibration_basis_mismatch(tmp_path):
    a, _ = _write(tmp_path, "a.h5")
    cal = _calibration(tmp_path / "cal.pkl", [0.0] * 5, np.eye(5) * 0.01)
    with open(cal, "rb") as f:
        d = pickle.load(f)
    d["basis_sha256"] = "f" * 64
    with open(cal, "wb") as f:
        pickle.dump(d, f)
    with pytest.raises(ValueError, match="different parameter basis"):
        Flux(spl_file=[a], cal_file=cal, debug=0)


def test_bundle_verifies_files(tmp_path):
    _, sha = _write(tmp_path, "a.h5")
    cal = _calibration(tmp_path / "cal.pkl", [0.0] * 5, np.eye(5) * 0.01)
    from daemonflux.metadata import file_sha256

    manifest = {
        "format": "daemonflux-bundle",
        "bundle_id": "test",
        "files": [{"path": "a.h5", "sha256": sha}],
        "calibration": {"path": "cal.pkl", "sha256": file_sha256(cal)},
    }
    (tmp_path / "bundle.json").write_text(json.dumps(manifest))
    flux = Flux(bundle=tmp_path / "bundle.json", debug=0)
    assert flux.calibration_info["calibration_id"] == "test_20261001a"
    manifest["files"][0]["sha256"] = "0" * 64
    (tmp_path / "bundle.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="sha256"):
        Flux(bundle=tmp_path / "bundle.json", debug=0)


def test_legacy_conversion_is_lossless(tmp_path):
    from daemonflux.convert import convert_legacy

    legacy = HERE / "test_daemonsplines_generic_202303_1.pkl"
    cal = HERE / "test_calibration_default_202303_1.pkl"
    written = convert_legacy(legacy, tmp_path, build="test")
    old = Flux(spl_file=str(legacy), cal_file=str(cal), debug=0)
    new = Flux(spl_file=list(written), cal_file=str(cal), debug=0)
    E = np.geomspace(1.0, 1e5, 40)
    for exp in old.supported_fluxes:
        angle = old[exp].zenith_angles[0]
        for q in ("mu+", "numu", "antinue"):
            if q not in old[exp]._quantities:
                continue
            npt.assert_allclose(
                new.flux(E, angle, q, exp=exp), old.flux(E, angle, q, exp=exp), rtol=1e-12
            )
            npt.assert_allclose(
                new.error(E, angle, q, exp=exp),
                old.error(E, angle, q, exp=exp),
                rtol=1e-12,
            )


UG_PARAMS = [{"name": "WIPP_density", "group": "underground", "units": "fractional"}]


def _underground(rng):
    depth = np.linspace(0.5, 14.0, 28)
    n_rows = len(PARAMS) + len(UG_PARAMS)
    curve = {
        s: {
            "x": depth,
            "value": 1e-6 * np.exp(-depth / (2.0 + 0.1 * k)),
            "jacobian": rng.uniform(-0.3, 0.3, (n_rows, depth.size)),
        }
        for k, s in enumerate(("mu+", "mu-"))
    }
    total = {
        s: {
            "x": [1.507],
            "value": [2.4e-7 + 0.1e-7 * k],
            "jacobian": rng.uniform(-0.3, 0.3, (n_rows, 1)),
            "curvature": rng.uniform(-0.1, 0.1, (n_rows, 1)),
        }
        for k, s in enumerate(("mu+", "mu-"))
    }
    return {"depth-ug-LNGS": curve, "total-ug-wipp": total}


def test_underground_tables_roundtrip_and_evaluate(tmp_path):
    rng = np.random.default_rng(7)
    tables = _underground(rng)
    path = tmp_path / "ug.h5"
    write_response_file(
        path,
        {"parameters": PARAMS, "underground_parameters": UG_PARAMS},
        _profiles(),
        covariance=0.01 * np.eye(len(PARAMS)),
        underground=tables,
        underground_metadata={"total-ug-wipp": {"kind": "total", "lab": "WIPP"}},
    )
    lib = read_response_files([path])
    assert lib.underground_metadata["total-ug-wipp"]["lab"] == "WIPP"
    assert [p["name"] for p in lib.underground_parameters] == ["WIPP_density"]
    # Underground parameters are nuisances, not part of the calibration basis.
    assert lib.basis_sha256 == basis_sha256(normalize(PARAMS))
    flux = Flux(spl_file=[str(path)], use_calibration=False, debug=0)
    assert flux.underground_labels == ["depth-ug-LNGS", "total-ug-wipp"]
    total = tables["total-ug-wipp"]
    npt.assert_allclose(
        flux.underground("total-ug-wipp"), total["mu+"]["value"][0] + total["mu-"]["value"][0]
    )
    # Raw density shift: F = F0 (1 + J d + c d^2 / 2) for an additive linear parameter.
    d = 0.05
    expect = sum(
        t["value"][0] * (1 + t["jacobian"][-1, 0] * d + 0.5 * t["curvature"][-1, 0] * d**2)
        for t in total.values()
    )
    npt.assert_allclose(flux.underground("total-ug-wipp", params={"WIPP_density": d}), expect)
    curve = tables["depth-ug-LNGS"]
    npt.assert_allclose(
        flux.underground("depth-ug-LNGS", "muratio"), curve["mu+"]["value"] / curve["mu-"]["value"]
    )
    # Depth curves interpolate log-log between the tabulated depths.
    mid = flux.underground("depth-ug-LNGS", "mu+", depth=[np.sqrt(0.5)])
    npt.assert_allclose(mid, np.sqrt(curve["mu+"]["value"][0] * curve["mu+"]["value"][1]))
    grad = flux.underground_gradient("total-ug-wipp")
    assert grad.shape == (len(PARAMS) + 1, 1)
    npt.assert_allclose(
        grad[-1, 0], sum(t["value"][0] * t["jacobian"][-1, 0] for t in total.values())
    )
    with pytest.raises(KeyError, match="parameter unknown"):
        flux.underground("total-ug-wipp", params={"nope": 1.0})


def normalize(params):
    from daemonflux.response import normalize_parameters

    return normalize_parameters(params)


def test_underground_rows_and_labels_are_checked(tmp_path):
    rng = np.random.default_rng(3)
    tables = _underground(rng)
    with pytest.raises(ValueError, match="rows"):
        write_response_file(
            tmp_path / "bad.h5", {"parameters": PARAMS}, _profiles(), underground=tables
        )
    meta = {"parameters": PARAMS, "underground_parameters": UG_PARAMS}
    with pytest.raises(ValueError, match="must not contain"):
        write_response_file(
            tmp_path / "bad.h5", meta, _profiles(), underground={"a/b": tables["total-ug-wipp"]}
        )


def _helicity(rng, x, n_rows, curvature=False):
    out = {}
    for c in ("mu+", "mu-"):
        for h in ("_l", "_r", "_0"):
            out[c + h] = {
                "x": x,
                "value": rng.uniform(0.5, 2.0, len(x)) * 1e-3,
                "jacobian": rng.uniform(-0.3, 0.3, (n_rows, len(x))),
            }
            if curvature:
                out[c + h]["curvature"] = rng.uniform(-0.1, 0.1, (n_rows, len(x)))
    return out


def test_helicity_and_underground_derived(tmp_path):
    rng = np.random.default_rng(11)
    n_rows = len(PARAMS) + len(UG_PARAMS)
    stopping = _helicity(rng, [1.0], n_rows, curvature=True)
    r_plus, r_minus = 0.718, 0.051
    meta_stop = {
        "kind": "stopping",
        "derived": [
            {
                "name": "R",
                "numerator": {"mu+_l": 1.0, "mu+_r": 1.0, "mu+_0": 1.0},
                "denominator": {"mu-_l": 1.0, "mu-_r": 1.0, "mu-_0": 1.0},
            },
            {
                "name": "P0_eff",
                "numerator": {
                    "mu+_l": r_plus,
                    "mu+_r": -r_plus,
                    "mu-_r": r_minus,
                    "mu-_l": -r_minus,
                },
                "denominator": {
                    **{f"mu+{h}": r_plus for h in ("_l", "_r", "_0")},
                    **{f"mu-{h}": r_minus for h in ("_l", "_r", "_0")},
                },
                "constants": {"r+": r_plus, "r-": r_minus},
            },
        ],
    }
    profiles = _profiles()
    x = profiles["site"]["0.0000"]["mu+"]["x"]
    for angle, tables in profiles["site"].items():
        tables.update(_helicity(rng, x, len(PARAMS)))
    path = tmp_path / "hel.h5"
    write_response_file(
        path,
        {"parameters": PARAMS, "underground_parameters": UG_PARAMS},
        profiles,
        covariance=0.01 * np.eye(len(PARAMS)),
        underground={"stopping-ug-superk": stopping},
        underground_metadata={"stopping-ug-superk": meta_stop},
    )
    flux = Flux(spl_file=[str(path)], use_calibration=False, debug=0)
    n = {k: v["value"][0] for k, v in stopping.items()}
    plus = n["mu+_l"] + n["mu+_r"] + n["mu+_0"]
    minus = n["mu-_l"] + n["mu-_r"] + n["mu-_0"]
    npt.assert_allclose(flux.underground("stopping-ug-superk", "R"), plus / minus)
    npt.assert_allclose(flux.underground("stopping-ug-superk", "muratio"), plus / minus)
    npt.assert_allclose(flux.underground("stopping-ug-superk", "muflux"), plus + minus)
    npt.assert_allclose(flux.underground("stopping-ug-superk", "mu+"), plus)
    npt.assert_allclose(
        flux.underground("stopping-ug-superk", "mu+_polarization"),
        (n["mu+_r"] - n["mu+_l"]) / plus,
    )
    p0 = (r_plus * (n["mu+_l"] - n["mu+_r"]) + r_minus * (n["mu-_r"] - n["mu-_l"])) / (
        r_plus * plus + r_minus * minus
    )
    npt.assert_allclose(flux.underground("stopping-ug-superk", "P0_eff"), p0)
    # Gradient of a metadata quantity by finite difference in a raw parameter.
    grad = flux.underground_gradient("stopping-ug-superk", "P0_eff")
    h = 1e-6
    up = flux.underground("stopping-ug-superk", "P0_eff", params={"WIPP_density": h})
    down = flux.underground("stopping-ug-superk", "P0_eff", params={"WIPP_density": -h})
    npt.assert_allclose(grad[-1, 0], (up - down) / (2 * h), rtol=1e-5)
    # Surface profiles: stored totals stay, helicity polarization is derived.
    tab = profiles["site"]["0.0000"]
    pol = (tab["mu-_r"]["value"] - tab["mu-_l"]["value"]) / sum(
        tab["mu-" + h]["value"] for h in ("_l", "_r", "_0")
    )
    npt.assert_allclose(flux.flux(x, "0.0000", "mu-_polarization", exp="site"), pol)
    npt.assert_allclose(
        flux.flux(x, "0.0000", "muratio", exp="site"),
        tab["mu+"]["value"] / tab["mu-"]["value"],
    )
    with pytest.raises(KeyError, match="quantity must be one of"):
        flux.underground("stopping-ug-superk", "numuflux")


def _extra_library(tmp_path, extra_shifts="default", **kw):
    """Library with two extra parameters, and its calibration."""
    rng = np.random.default_rng(5)
    extra = [
        {"name": f"extra_{i}", "group": "extra", "units": "sigma"} for i in (1, 2)
    ]
    profiles = _profiles()
    for species in profiles["site"].values():
        for table in species.values():
            table["jacobian"] = np.vstack(
                [table["jacobian"], 0.05 * rng.normal(size=(2, len(table["x"])))]
            )
            if table.get("curvature") is not None:
                table["curvature"] = np.vstack(
                    [table["curvature"], np.zeros((2, len(table["x"])))]
                )
    params = PARAMS + extra
    path = tmp_path / "extra.h5"
    write_response_file(path, {"parameters": params}, profiles)
    n = len(PARAMS)
    root = 0.1 * rng.normal(size=(n, n))
    cov = np.eye(n + 2)
    cov[:n, :n] = root @ root.T + 0.01 * np.eye(n)
    shifts = 0.05 * rng.normal(size=(n, 2))
    names = [p["name"] for p in params]
    calibration = {
        "cov_params": names,
        "cov_matrix": kw.get("cov", cov),
        "params": {k: {"value": 0.0, "number": i} for i, k in enumerate(names)},
    }
    if isinstance(extra_shifts, str):
        calibration["extra_shifts"] = shifts
    elif extra_shifts is not None:
        calibration["extra_shifts"] = extra_shifts
    cal = tmp_path / "extra_cal.pkl"
    with open(cal, "wb") as f:
        pickle.dump(calibration, f)
    return path, cal, cov[:n, :n], shifts


def test_extra_error_in_error_and_chi2(tmp_path):
    path, cal, cov, shifts = _extra_library(tmp_path)
    add = shifts @ shifts.T
    flux = Flux(spl_file=path, cal_file=cal)
    entry = flux["site"]
    names = [p["name"] for p in PARAMS]
    assert entry.parameter_names == names
    np.testing.assert_allclose(entry.covariance, cov + add)

    shift = {names[0]: 1.0, names[1]: -0.5}
    sigma = np.sqrt(np.diag(cov + add))
    vector = np.zeros(len(names))
    vector[:2] = sigma[:2] * [1.0, -0.5]
    expected = vector @ np.linalg.inv(cov + add) @ vector
    np.testing.assert_allclose(flux.chi2(shift, exp="site"), expected)

    angle = entry.zenith_angles[0]
    energy = np.array([3.0, 10.0])
    full = Flux(spl_file=path, cal_file=cal, scheme="full")["site"]
    for quantity in ("numu", "numuflux", "numuratio"):
        assert entry.gradient(energy, angle, quantity).shape[0] == len(names)
        both = full.gradient(energy, angle, quantity)
        g, x = both[: len(names)], both[len(names) :]
        assert x.shape[0] == 2
        total = np.sqrt(np.einsum("pe,pq,qe->e", g, cov, g) + np.sum(x**2, axis=0))
        np.testing.assert_allclose(entry.error(energy, angle, quantity), total)
        np.testing.assert_allclose(full.error(energy, angle, quantity), total)
    with pytest.raises(KeyError):
        entry.flux(energy, angle, "numu", {"extra_1": 1.0})
    # Excluding a parameter keeps the matching rows of both covariances
    short = Flux(spl_file=path, cal_file=cal, exclude=[names[0]])["site"]
    np.testing.assert_allclose(short.covariance, (cov + add)[1:, 1:])


def test_extra_error_needs_its_covariance(tmp_path):
    path, cal, _, _ = _extra_library(tmp_path, extra_shifts=None)
    with pytest.raises(ValueError, match="extra_shifts"):
        Flux(spl_file=path, cal_file=cal)
    path, cal, _, _ = _extra_library(tmp_path, extra_shifts=np.eye(2))
    with pytest.raises(ValueError, match="shape"):
        Flux(spl_file=path, cal_file=cal)
    wrong = np.eye(len(PARAMS) + 2)
    wrong[-1, 0] = wrong[0, -1] = 0.1
    path, cal, _, _ = _extra_library(tmp_path, cov=wrong)
    with pytest.raises(ValueError, match="independent"):
        Flux(spl_file=path, cal_file=cal)
    # Without a calibration the extra parameters stay hidden
    entry = Flux(spl_file=path, use_calibration=False)["site"]
    assert entry.parameter_names == [p["name"] for p in PARAMS]
    with pytest.raises(ValueError, match="needs a calibration"):
        Flux(spl_file=path, use_calibration=False, scheme="full")


def test_full_scheme_and_translation(tmp_path):
    path, cal, cov, shifts = _extra_library(tmp_path)
    names = [p["name"] for p in PARAMS]
    reduced = Flux(spl_file=path, cal_file=cal)
    full = Flux(spl_file=path, cal_file=cal, scheme="full")
    assert full["site"].parameter_names == names + ["extra_1", "extra_2"]
    n = len(names)
    np.testing.assert_allclose(full["site"].covariance[:n, :n], cov)
    np.testing.assert_allclose(full["site"].covariance[n:, n:], np.eye(2))
    assert full.chi2({"extra_1": 2.0}, exp="site") == pytest.approx(4.0)

    knobs = dict(zip(names, np.random.default_rng(3).normal(size=n)))
    for flux in (reduced, full):  # both schemes offer the translation
        translated = flux.to_full_scheme(knobs, exp="site")
        assert list(translated) == names + ["extra_1", "extra_2"]
        np.testing.assert_allclose(
            full.chi2(translated, exp="site"), reduced.chi2(knobs, exp="site")
        )
        back = flux.to_reduced_scheme(translated, exp="site")
        np.testing.assert_allclose([back[k] for k in names], list(knobs.values()))
    # An extra parameter becomes its shift of the main parameters
    sigma = np.sqrt(np.diag(cov + shifts @ shifts.T))
    one = full.to_reduced_scheme({"extra_2": 1.0}, exp="site")
    np.testing.assert_allclose([one[k] for k in names], shifts[:, 1] / sigma)
    with pytest.raises(KeyError, match="extra_1"):
        reduced.to_full_scheme({"extra_1": 1.0}, exp="site")
    with pytest.raises(ValueError, match="scheme"):
        Flux(spl_file=path, cal_file=cal, scheme="all")


def test_full_scheme_needs_an_extra_error(tmp_path):
    path = tmp_path / "plain.h5"
    write_response_file(path, {"parameters": PARAMS}, _profiles())
    names = [p["name"] for p in PARAMS]
    cal = tmp_path / "plain_cal.pkl"
    with open(cal, "wb") as f:
        pickle.dump(
            {
                "cov_params": names,
                "cov_matrix": np.eye(len(names)),
                "params": {k: {"value": 0.0, "number": i} for i, k in enumerate(names)},
            },
            f,
        )
    with pytest.raises(ValueError, match="no full scheme"):
        Flux(spl_file=path, cal_file=cal, scheme="full")
    entry = Flux(spl_file=path, cal_file=cal)["site"]
    with pytest.raises(ValueError, match="only one"):
        entry.to_full_scheme({})
