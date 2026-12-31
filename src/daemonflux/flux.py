from typing import Dict, Optional, Union, Tuple, Generator, List
import numpy as np
import pickle
import pathlib
from .utils import grid_cov, is_iterable, format_angle, _cached_data_dir
from contextlib import contextmanager
from .metadata import (
    validate_metadata,
    validate_covariance,
    validate_calibration_parameters,
    validate_extra_error,
)

# # Anatoli's installation requires me to add this
# import sys
# from scipy.interpolate import fitpack2
# sys.modules["scipy.interpolate._fitpack2"] = sys.modules["scipy.interpolate.fitpack2"]


base_path = pathlib.Path(__file__).parent.absolute()


def _unpack_extra(extra):
    """Split the optional sixth item of a spline file into its three parts.

    Over time this slot has held three things, and all of them still load:

    * height-dependent splines on their own (the first height-grid files);
    * a dictionary with ``linear_quantities`` and, optionally, ``height_data``
      (the 20260326 splines);
    * a response-library description with ``schema_version``, which may also
      carry ``linear_quantities`` and ``height_data``.

    Returns ``(metadata, linear_quantities, height_data)``; absent parts are None.
    """
    if not isinstance(extra, dict):
        return None, None, extra
    if "schema_version" in extra:
        return extra, extra.get("linear_quantities"), extra.get("height_data")
    if "linear_quantities" in extra:
        return None, extra["linear_quantities"], extra.get("height_data")
    return None, None, extra


class Parameters:
    """Class to store parameters and their covariance matrix.

    Parameters
    ----------
    known_parameters : list of str
        List of parameter names.
    values : np.ndarray, shape (n_params,)
        Array of parameter values.
    cov : np.ndarray, shape (n_params, n_params)
        Covariance matrix of parameters. If the library has an extra flux error,
        this covariance includes it.
    groups : dict, optional
        Group of each parameter.
    error_cov : np.ndarray, optional
        Covariance without the extra flux error, for libraries that have one. The
        flux error adds that part exactly. Default: ``cov``.
    extra_names : list of str, optional
        Hidden parameters of the response files that carry the extra flux error.
    schemes : dict, optional
        For libraries with an extra flux error, what is needed to translate between
        the reduced and the full scheme: ``names``, ``extra_names``, ``cov`` (of
        ``names``, without the extra error) and ``shifts`` (see ``extra_shifts`` in
        ``validate_extra_error``).
    """

    def __init__(
        self,
        known_parameters: List[str],
        values: np.ndarray,
        cov: np.ndarray,
        groups=None,
        error_cov=None,
        extra_names=(),
        schemes=None,
    ):
        self.known_parameters = known_parameters
        self.groups = (
            dict(groups)
            if groups is not None
            else {p: "primary" if "GSF" in p else "hadronic" for p in known_parameters}
        )
        self._n_non_gsf = sum(self.groups[p] == "hadronic" for p in known_parameters)
        self.values = values
        self._unmodified_values = np.copy(values)
        self.cov = cov
        self._error_cov = error_cov
        self.extra_names = list(extra_names)
        self.schemes = schemes

    @property
    def error_cov(self) -> np.ndarray:
        """Covariance for the error of the flux, without the extra flux error."""
        return self.cov if self._error_cov is None else self._error_cov

    @property
    def invcov(self) -> np.ndarray:
        """Inverse of the covariance matrix of parameters.

        Returns
        -------
        np.ndarray, shape (n_params, n_params)
            Inverse of the covariance matrix.
        """
        if self.cov is None:
            raise ValueError(
                "This library has no prior covariance yet; load a calibration "
                "to evaluate uncertainties or parameter shifts"
            )
        return np.linalg.inv(self.cov)

    @property
    def errors(self) -> np.ndarray:
        """Errors of parameters.

        Returns
        -------
        np.ndarray, shape (n_params,)
            Array of parameter errors.
        """
        if self.cov is None:
            raise ValueError(
                "This library has no prior covariance yet; load a calibration "
                "to evaluate uncertainties or parameter shifts"
            )
        return np.sqrt(np.diag(self.cov))

    @property
    def chi2(self) -> float:
        """
        Returns the chi-square value of the parameters.

        Parameters
        ----------
        params: dict
            Dictionary of modified parameters

        Returns
        -------
        numpy.ndarray
            Chi-square value associated with params
        """
        return np.sum(grid_cov(self.values - self._unmodified_values, self.invcov))

    def __iter__(self) -> Generator[Tuple[str, float], None, None]:
        """Iterate over the parameters.

        Yields
        ------
        str
            Parameter name.
        float
            Parameter value.
        """
        for p, pv in zip(self.known_parameters, self.values):
            yield p, pv


class Flux:
    """
    This class encapsulates the behavior of a Flux.

    Attributes
    ----------
    exclude : list
        A list of items to be excluded.
    _debug : int
        Debug level.
    supported_fluxes : list
        A list of fluxes supported.

    """

    _default_url = (
        "https://github.com/mceq-project/daemonflux/releases/download/prerelease/"
    )
    _default_spl_file = "daemonsplines_{location}_{rev}.pkl"
    _default_cal_file = "daemonsplines_calibration_{cset}_{rev}.pkl"
    _revision = "202303_2"

    def __init__(
        self,
        location="generic",
        spl_file=None,
        cal_file=None,
        calibration_set="default",
        use_calibration=True,
        uncorrelated_hadr_errors=False,
        exclude=[],
        keep_old_revisions=False,
        debug=1,
        bundle=None,
        scheme="reduced",
    ) -> None:
        """
        Initialize the Flux instance.

        Parameters
        ----------
        location : str, optional
            Location to be used, default is "generic".
        spl_file : str or list of str, optional
            Path to a spline file, or to one or more response files (format
            version 2) that share a parameter basis.
        cal_file : str, optional
            Path to the calibration file.
        use_calibration : bool, optional
            Flag indicating whether to use calibration, default is True.
        uncorrelated_hadr_errors: bool, optional
            Flag indicating whether to use uncorrelated hadronic errors
            (during calibration), default is False.
        calibration_set : str, optional
            Calibration set to be used. Default is "default". Optional is "with_deis".
        exclude : list, optional
            A list of parameters to be excluded, default is an empty list.
        keep_old_revisions : bool, optional
            Flag indicating whether to keep old spline file revisions, default is False.
        debug : int, optional
            Debug level, default is 1.
        bundle : str, optional
            Path to a bundle manifest listing response files and a calibration
            with their sha256. Every file is verified before it is used.
        scheme : str, optional
            For libraries with an extra flux error. "reduced" (default) has only the
            main parameters, and their ``chi2`` includes the extra error
            approximately. "full" also has the parameters of the extra error, so
            ``chi2`` is exact. Fits of the flux itself need "full". Translate
            shifts with ``to_full_scheme`` and ``to_reduced_scheme``.
        """
        if scheme not in ("reduced", "full"):
            raise ValueError(f"scheme must be 'reduced' or 'full', not {scheme!r}")
        self.scheme = scheme
        self.exclude = exclude
        self._debug = debug
        self._uncorrelated_hadr_errors = uncorrelated_hadr_errors
        self.sky_sites = []

        self._expected_sha256 = {}
        self.bundle = None
        if bundle is not None:
            from .response import read_bundle

            self.bundle, files, calibration = read_bundle(bundle)
            spl_file = [f for f, _ in files]
            self._expected_sha256 = {f: sha for f, sha in files if sha}
            if calibration is not None and use_calibration and cal_file is None:
                cal_file = calibration[0]
                if calibration[1]:
                    self._expected_sha256[cal_file] = calibration[1]
            if cal_file is None:
                use_calibration = False

        # Define location or spl_file
        assert location or spl_file, "Either location or spl_file must be defined."

        spl_file = (
            spl_file
            if spl_file
            else _cached_data_dir(
                self._default_url
                + self._default_spl_file.format(location=location, rev=self._revision)
            )
        )
        if not use_calibration or not calibration_set:
            cal_file = None
        elif use_calibration and cal_file is None:
            cal_file = _cached_data_dir(
                self._default_url
                + self._default_cal_file.format(cset=calibration_set, rev=self._revision)
            )

        self._load_splines(spl_file, cal_file)
        if not keep_old_revisions:
            self._cleanup_old_revisions()

    def _cleanup_old_revisions(self):
        """
        Clean up old revisions of the data.
        """
        import pathlib

        for f in pathlib.Path(base_path / "data").glob("daemonsplines*.pkl"):
            if self._revision not in str(f):
                print("Removing old version", f)
                f.unlink()

    def _load_splines(self, spl_file, cal_file):
        """
        Load splines from given files.

        Parameters
        ----------
        spl_file : str
            Path to the spline file.
        cal_file : str
            Path to the calibration file.
        """
        from copy import deepcopy

        from .response import is_response_file

        paths = [spl_file] if isinstance(spl_file, (str, pathlib.Path)) else list(spl_file)
        for path in paths:
            assert pathlib.Path(path).is_file(), f"Spline file {path} not found."
        if len(paths) > 1 or is_response_file(paths[0]):
            return self._load_responses(paths, cal_file)
        spl_file = paths[0]
        with open(spl_file, "rb") as f:
            if self._debug > 2:
                print("Loading splines from", spl_file)
            payload = pickle.load(f)
            (
                known_pars,
                self._fl_spl,
                self._jac_spl,
                cov,
            ) = payload[:4]
        extra = payload[5] if len(payload) > 5 else None
        metadata, self._linear_quantities, self._height_data = _unpack_extra(extra)
        self.metadata = validate_metadata(metadata, known_pars)
        groups = (
            None
            if self.metadata is None
            else {p["name"]: p["group"] for p in self.metadata["parameters"]}
        )
        if self.metadata is not None:
            cov = validate_covariance(cov, len(known_pars))

        params = self._make_parameters(known_pars, cov, groups, cal_file)

        # If multiple locations inside the spline file, create a FluxEntry for each
        self.supported_fluxes = []
        for exp in self._fl_spl:
            # Pass per-experiment height data if available
            exp_height_data = None
            if self._height_data is not None and exp in self._height_data.get(
                "fl_spl", {}
            ):
                exp_height_data = {
                    "height_grid_km": self._height_data["height_grid_km"],
                    "fl_spl": self._height_data["fl_spl"][exp],
                    "jac_spl": self._height_data["jac_spl"][exp],
                }
            subflux = _FluxEntry(
                exp,
                self._fl_spl[exp],
                self._jac_spl[exp],
                deepcopy(params),
                self._debug,
                height_data=exp_height_data,
                linear_quantities=self._linear_quantities,
            )
            setattr(self, exp, subflux)
            self.supported_fluxes.append(exp)

    def _load_responses(self, paths, cal_file):
        """Load version-2 response files that share one parameter basis."""
        from copy import deepcopy

        from .response import ResponseModel, read_response_files

        library = read_response_files(
            [str(p) for p in paths], {str(k): v for k, v in self._expected_sha256.items()}
        )
        self.library = library
        self.response_files = library.files
        self.metadata = {"schema_version": 2, "parameters": library.parameters,
                         "basis_sha256": library.basis_sha256, "files": library.metadata}
        self._linear_quantities, self._height_data = None, None
        self._fl_spl = library.profiles
        groups = {p["name"]: p["group"] for p in library.parameters}
        # Files converted from legacy libraries without parameter metadata keep
        # the name-based calibration binding of those libraries.
        strict = any(m.get("calibration_binding", "position") == "position"
                     for m in library.metadata)
        params = self._make_parameters(
            library.names, library.covariance, groups, cal_file,
            basis_sha256=library.basis_sha256, strict=strict,
        )
        model = ResponseModel(library.parameters)
        self._underground_params = deepcopy(params)
        self._underground_model = None
        if library.underground:
            from .response import GROUPS, UNDERGROUND_GROUPS

            self._underground_model = ResponseModel(
                library.parameters + library.underground_parameters,
                GROUPS + UNDERGROUND_GROUPS,
            )
        self.supported_fluxes = []
        for profile, angles in library.profiles.items():
            entry = _ResponseEntry(
                profile, angles, library.derived[profile], model, deepcopy(params),
                self._debug,
            )
            setattr(self, profile, entry)
            self.supported_fluxes.append(profile)
        from .sky import _SkyEntry

        for site, description in library.sky.items():
            if site in library.profiles:
                raise ValueError(f"Sky site {site} has the name of a profile")
            entry = _SkyEntry(site, description, library, model, deepcopy(params),
                              self._debug)
            setattr(self, site, entry)
            self.supported_fluxes.append(site)
            self.sky_sites.append(site)

    def _make_parameters(
        self, known_pars, cov, groups, cal_file, basis_sha256=None, strict=None
    ):
        """Parameter values and covariance, from a calibration if one is given.

        A calibration binds to the parameter vector by name and position. When
        both the response files and the calibration record a parameter basis,
        the two must agree.
        """
        from .utils import rearrange_covariance

        self.calibration_info = None
        known_parameters = []
        for k in known_pars:
            if k in self.exclude:
                continue
            if k.startswith("total_"):
                continue
            known_parameters.append(k)

        if cal_file is None:
            print("No calibration used.")
            if self.scheme == "full":
                raise ValueError("The full scheme needs a calibration")
            if groups is not None and "extra" in groups.values():
                if cov is not None:
                    raise ValueError("An extra flux error needs a calibration")
                known_parameters = [p for p in known_parameters if groups[p] != "extra"]
            keep = [known_pars.index(p) for p in known_parameters]
            if cov is not None:
                cov = np.asarray(cov)[np.ix_(keep, keep)]
            params = Parameters(
                known_parameters,
                np.zeros(len(known_parameters)),
                cov,
                groups=groups,
            )
            assert (
                params.cov is None or params.cov.shape == (len(known_parameters),) * 2
            ), (
                f"covariance shape {params.cov.shape} is not consistent"
                + f" with the number of parameters {len(known_parameters)}"
            )
        else:
            assert pathlib.Path(cal_file).is_file(), (
                f"Calibration file {cal_file} not found."
            )
            expected = self._expected_sha256.get(str(cal_file))
            if expected is not None:
                from .metadata import file_sha256

                if file_sha256(cal_file) != expected:
                    raise ValueError(f"Calibration {cal_file} does not match its sha256")
            with open(str(cal_file), "rb") as f:
                if self._debug > 2:
                    print("Loading calibration from", cal_file)
                calibration_d = pickle.load(f, encoding="latin1")
            strict = self.metadata is not None if strict is None else strict
            validate_calibration_parameters(calibration_d, known_pars, required=strict)
            recorded = calibration_d.get("basis_sha256") if isinstance(calibration_d, dict) else None
            if basis_sha256 is not None and recorded is not None and recorded != basis_sha256:
                raise ValueError(
                    "The calibration was fitted in a different parameter basis "
                    f"({recorded}) than the response files ({basis_sha256})"
                )
            self.calibration_info = {
                k: calibration_d[k]
                for k in ("calibration_id", "version", "fit_id", "inputs", "basis_sha256",
                          "spline_sha256", "production_ready")
                if isinstance(calibration_d, dict) and k in calibration_d
            }

            param_values = []
            for ip, n in enumerate(known_parameters):
                try:
                    param_values.append(calibration_d["params"][n]["value"])
                except KeyError:
                    raise KeyError("No calibration for", n)

            # Reorder the covariance such that it corresponds to the know_params order
            original_param_order = dict(
                [
                    (p, ip)
                    for ip, p in enumerate(calibration_d["cov_params"])
                    if p in known_parameters
                ]
            )
            n_physics_params = max(original_param_order.values()) + 1

            assert sorted(original_param_order.keys()) == sorted(known_parameters), (
                "Parameters inconsistent between spl and calibration file"
            )

            # Create a new covariance with the correct order of parameters
            cov = rearrange_covariance(
                original_param_order,
                known_parameters,
                calibration_d["cov_matrix"][:n_physics_params, :n_physics_params],
            )

            # Check if the the rearranged cov is correct
            for ip, pi in enumerate(known_parameters):
                for jp, pj in enumerate(known_parameters):
                    assert (
                        calibration_d["cov_matrix"][
                            original_param_order[pi], original_param_order[pj]
                        ]
                        == cov[ip, jp]
                    ), (
                        "Covariance for parameters "
                        + str(pi)
                        + " "
                        + str(pj)
                        + " incorrectly sorted."
                    )

            if self.metadata is not None:
                cov = validate_covariance(cov, len(known_parameters))
            params = Parameters(
                known_parameters, np.asarray(param_values), cov, groups=groups
            )
            if groups is not None and "extra" in groups.values():
                params = self._apply_scheme(params, calibration_d, known_pars)
            elif self.scheme == "full":
                raise ValueError("This library has no full scheme: it has no extra flux error")

        if self._uncorrelated_hadr_errors:
            if params.cov is None:
                raise ValueError(
                    "Cannot remove hadronic correlations: this library has no prior covariance"
                )
            indices = [
                i
                for i, p in enumerate(known_parameters)
                if params.groups[p] == "hadronic"
            ]
            # Remove the correlations between hadronic parameters but keep
            # the size of each one's uncertainty. Older files are tabulated per
            # standard deviation, so there each variance is simply one. Files
            # with a parameter description can use other units, e.g. a
            # fractional yield change, whose variances must be kept as given.
            diagonal = (
                np.ones(len(indices))
                if self.metadata is None
                else np.diag(params.cov)[indices]
            )
            params.cov[np.ix_(indices, indices)] = np.diag(diagonal)
            params.schemes = None  # the translation needs the fitted correlations
            if params.extra_names:
                error_cov = params.error_cov
                error_cov[np.ix_(indices, indices)] = np.diag(np.diag(error_cov)[indices])
        return params

    def _apply_scheme(self, params, calibration, known_pars):
        """Treat the extra parameters as ``self.scheme`` says.

        Parameters
        ----------
        params : Parameters
            All parameters of the response files that are not excluded.
        calibration : dict
            Content of the calibration file, with ``extra_shifts``.
        known_pars : list of str
            Parameters of the response files, the order of ``extra_shifts``.

        Returns
        -------
        Parameters
            "reduced": without the extra parameters, ``cov`` includes their error.
            "full": all parameters.
        """
        names = np.array(params.known_parameters)
        is_extra = np.array([params.groups[n] == "extra" for n in names])
        rows = [n for n in known_pars if params.groups[n] != "extra"]
        columns = [n for n in known_pars if params.groups[n] == "extra"]
        shifts = validate_extra_error(
            calibration, params.cov, is_extra, (len(rows), len(columns))
        )
        if np.any(params.values[is_extra] != 0):
            raise ValueError("Extra parameters must have the value 0")
        # Only the parameters that are not in ``exclude``
        shifts = shifts[
            np.ix_(
                [rows.index(n) for n in names[~is_extra]],
                [columns.index(n) for n in names[is_extra]],
            )
        ]
        cov = params.cov[np.ix_(~is_extra, ~is_extra)]
        schemes = {
            "names": names[~is_extra].tolist(),
            "extra_names": names[is_extra].tolist(),
            "cov": cov.copy(),
            "shifts": shifts,
        }
        if self.scheme == "full":
            params.schemes = schemes
            return params
        return Parameters(
            schemes["names"],
            params.values[~is_extra],
            cov + shifts @ shifts.T,
            groups=params.groups,
            error_cov=cov,
            extra_names=schemes["extra_names"],
            schemes=schemes,
        )

    @property
    def underground_labels(self):
        """Underground tables of a version-2 library (e.g. totals, depth curves)."""
        library = getattr(self, "library", None)
        return sorted(library.underground) if library is not None else []

    @property
    def underground_parameters(self):
        """Names of the underground nuisance parameters (e.g. rock densities)."""
        library = getattr(self, "library", None)
        return [p["name"] for p in library.underground_parameters] if library else []

    def _underground_evaluate(self, label, quantity, depth, params, gradient):
        if getattr(self, "_underground_model", None) is None or (
            label not in self.library.underground
        ):
            raise KeyError(
                f"Unknown underground table {label}; available: {self.underground_labels}"
            )
        tables = self.library.underground[label]
        if quantity in tables:
            num, den = {quantity: 1.0}, None
        else:
            derived = self.library.underground_derived[label]
            if quantity not in derived:
                raise KeyError(f"{label}: quantity must be one of {sorted(tables) + sorted(derived)}")
            num, den = derived[quantity]
        model = self._underground_model
        index = {name: i for i, name in enumerate(model.names)}
        base = self._underground_params
        theta = np.zeros(len(model.names))
        for name, value in base:
            theta[index[name]] = value
        extra = set(self.underground_parameters)
        for name, shift in (params or {}).items():
            if name in extra:
                theta[index[name]] = shift  # raw value, e.g. a fractional density shift
            elif name in base.known_parameters:
                k = base.known_parameters.index(name)
                theta[index[name]] += base.errors[k] * shift
            else:
                raise KeyError(f"Cannot modify {name}, parameter unknown.")
        first = next(iter(tables.values()))
        x = first.x if depth is None else np.atleast_1d(np.asarray(depth, dtype=float))
        if first.x.size > 1:
            lo, hi = first.domain
            assert np.min(x) >= lo * (1 - 1e-12) and np.max(x) <= hi * (1 + 1e-12), (
                f"{label}: depth out of range {lo:g} - {hi:g} km.w.e."
            )
        log_x = np.log(x)

        def combine(weights):
            total, grad = 0.0, 0.0
            for species, w in weights.items():
                f, g = model.evaluate(tables[species], log_x, theta, gradient)
                total = total + w * f
                if gradient:
                    grad = grad + w * g
            return total, grad

        n, gn = combine(num)
        if den is None:
            value, grad = n, gn
        else:
            d, gd = combine(den)
            value = n / d
            grad = (gn * d - n * gd) / d**2 if gradient else None
        return x, value, grad, index

    def underground(self, label, quantity="muflux", depth=None, params=None):
        """Underground muon quantity from a version-2 response library.

        Parameters
        ----------
        label : str
            Table name, one of ``underground_labels``: a total flux (one value,
            in cm^-2 s^-1) or a depth curve (intensity in cm^-2 s^-1 sr^-1
            against slant depth in km.w.e.).
        quantity : str
            A stored species ("mu+", "mu-" or helicity components such as
            "mu+_l"), "muflux" (their sum), "muratio", "mu+_polarization", or
            a quantity defined in the table metadata (e.g. "R", "P0_eff" of a
            stopping-muon table).
        depth : float or array, optional
            Slant depths in km.w.e. for depth curves; default the tabulated grid.
        params : dict, optional
            Shifts of the file parameters in units of their errors (as for
            ``flux``), and underground parameters (``underground_parameters``,
            e.g. "WIPP_density") as raw values.

        Returns
        -------
        float or np.ndarray
        """
        _, value, _, _ = self._underground_evaluate(label, quantity, depth, params, False)
        value = np.asarray(value)
        return float(value[0]) if value.size == 1 and depth is None else value

    def underground_gradient(self, label, quantity="muflux", depth=None, params=None):
        """d quantity / d parameter: rows ``params.known_parameters`` (per unit
        parameter value) followed by ``underground_parameters``."""
        _, _, grad, index = self._underground_evaluate(label, quantity, depth, params, True)
        names = list(self._underground_params.known_parameters) + self.underground_parameters
        return grad[[index[n] for n in names]]

    def __repr__(self):
        s = ""
        for exp in self._fl_spl:
            s += "{0}: [{1}]\n".format(exp, ", ".join(self._fl_spl[exp].keys()))
        for site in getattr(self, "sky_sites", []):
            sky = self[site]
            he = sky.high_energy
            s += "{0}: sky map, {1} azimuth x {2} zenith bins{3}\n".format(
                site, len(sky.azimuth_edges) - 1, len(sky.cos_zenith_edges) - 1,
                f", joined to {he['profile']} at {he['blend_GeV']} GeV" if he else "",
            )
        return s

    def print_locations(self):
        """
        Print the locations contained within the spline file.
        """
        print(self.__repr__())

    @property
    def zenith_angles(self, exp=""):
        """
        Retrieve zenith angles of splines for the specified location/experiment.

        Parameters
        ----------
        exp : str, optional
            Experiment name, default is an empty string.
        """
        if not exp and len(self.supported_fluxes) > 1:
            raise Exception("'exp' argument needs to be one of", self.supported_fluxes)
        if len(self.supported_fluxes) == 1:
            return self.__getattribute__(self.supported_fluxes[0]).zenith_angles
        else:
            return self.__getattribute__(exp).zenith_angles

    def _get_flux_instance(self, exp):
        """
        Retrieve the _FluxEntry indexed by an experiment or location.

        Parameters
        ----------
        exp : str
            Experiment name.
        """
        if not exp and len(self.supported_fluxes) > 1:
            raise Exception("'exp' argument needs to be one of", self.supported_fluxes)

        if len(self.supported_fluxes) == 1:
            return self.__getattribute__(self.supported_fluxes[0])
        else:
            return self.__getattribute__(exp)

    @property
    def quantities(self, exp=""):
        """
        Retrieve the quantities supported by the spline file.

        The default quantities are 'muflux', 'muratio', 'numuflux', 'numuratio',
        'nueflux', 'nueratio', 'flavorratio', 'mu+', 'mu-', 'numu', 'antinumu',
        'nue', 'antinue'. The quantities are the same for all locations. Those with
        'flux' in the names sums over conventional 'mu+' and 'mu-', and neutrino and
        antineutrino, respectively. Those with 'ratio' in the names are the ratios of
        the fluxes. Files with separated production channels also expose prompt
        quantities with the 'pr_' prefix and conventional-plus-prompt quantities with
        the 'total_' prefix.

        Parameters
        ----------
        exp : str, optional
            Experiment name, default is an empty string.
        """
        return self._get_flux_instance(exp)._quantities

    @property
    def params(self, exp=""):
        """
        Retrieve a list of the daemonflux parameters.

        Parameters
        ----------
        exp : str, optional
            Experiment name, default is an empty string.
        """
        return self._get_flux_instance(exp)._params

    def flux(
        self, energy, zenith_deg, quantity, params={}, exp="", height_km=None,
        azimuth_deg=None,
    ):
        """
        The flux of a given quantity for the specified energy energy and zenith angles.

        The flux is multiplied by E^3 in units of GeV^2/(cm^2 s sr).

        Parameters
        ----------
        energy : float or np.ndarray
            The energy energy in units of GeV.
        zenith_deg : float or str or list of float
            The zenith angle in degrees. If "average", the average flux over all
            zenith angles will be returned.
        quantity : str
            The type of flux to be returned.
        params : Dict[str, float], optional
            A dictionary of parameter values to shift daemonflux off the baseline.
        height_km : float, optional
            Altitude in km. Requires a spline file with height grid. Default: surface.
        azimuth_deg : float or np.ndarray, optional
            Azimuth in degrees, for a sky map (``sky_sites``). None averages over
            azimuth.

        Returns
        -------
        np.ndarray
            The flux multiplied by E^3 in units of GeV^2/(cm^2 s sr).

        Raises
        ------
        Exception
            If `zenith_deg` is "average" but splines do not contain average flux.
        """
        entry = self._get_flux_instance(exp)
        if exp in self.sky_sites:
            return entry.flux(
                energy, zenith_deg, quantity, params, height_km=height_km,
                azimuth_deg=azimuth_deg,
            )
        self._no_azimuth(exp, azimuth_deg)
        return entry.flux(energy, zenith_deg, quantity, params, height_km=height_km)

    def _no_azimuth(self, exp, azimuth_deg):
        if azimuth_deg is not None:
            raise ValueError(
                f"{exp or self.supported_fluxes[0]} has no azimuth dependence; "
                f"sky maps: {self.sky_sites}"
            )

    def error(
        self, energy, zenith_deg, quantity, only_hadronic=False, exp="", height_km=None,
        azimuth_deg=None,
    ):
        """
        The flux of a given quantity for the specified energy energy and zenith angles.

        The error is multiplied by E^3 in units of GeV^2/(cm^2 s sr).

        Parameters
        ----------
        energy : float or np.ndarray
            The energy energy for which to compute the error.
        zenith_deg : float or str or list of float
            The zenith angle in degrees, or a list of zenith angles.
        quantity : str
            The quantity to compute the error for.
        only_hadronic : bool, optional
            Whether to only include the hadronic error, excluding the cosmic ray flux
            error, by default False.
        height_km : float, optional
            Altitude in km. Requires a spline file with height grid. Default: surface.
        azimuth_deg : float or np.ndarray, optional
            Azimuth in degrees, for a sky map (``sky_sites``).

        Returns
        -------
        np.ndarray
            The error of the flux estimation.

        Raises
        ------
        Exception
            If `zenith_deg` is "average" but splines do not contain average flux.
        """
        entry = self._get_flux_instance(exp)
        if exp in self.sky_sites:
            return entry.error(
                energy, zenith_deg, quantity, only_hadronic, height_km=height_km,
                azimuth_deg=azimuth_deg,
            )
        self._no_azimuth(exp, azimuth_deg)
        return entry.error(
            energy, zenith_deg, quantity, only_hadronic, height_km=height_km
        )

    def chi2(self, params={}, exp=""):
        """
        Chi-square of parameter shifts, with the correlations of the parameters.

        Some libraries have an extra flux error: the part of the error that their
        parameters do not carry. The covariance used here includes it, as well as
        a shift of the parameters can, so it needs no further step in a fit.
        ``error`` includes it exactly. A fit of the flux itself should use
        ``Flux(..., scheme="full")``, where the chi2 is exact too.

        Parameters
        ----------
        params: dict
            Parameter shifts in units of their errors (1 = one sigma)

        Returns
        -------
        float
            Chi-square value associated with params
        """
        return self._get_flux_instance(exp).chi2(params)

    def to_full_scheme(self, params, exp=""):
        """
        Translate parameter shifts of the reduced scheme to the full scheme.

        Many shifts of the full scheme belong to the same reduced one. This is the
        most probable of them. It has the same chi2, and nearly the same flux.

        Parameters
        ----------
        params : dict
            Shifts in units of the errors of the reduced scheme.

        Returns
        -------
        dict
            All parameters of the full scheme, in units of their errors there.
        """
        return self._get_flux_instance(exp).to_full_scheme(params)

    def to_reduced_scheme(self, params, exp=""):
        """
        Translate parameter shifts of the full scheme to the reduced scheme.

        Approximate: flux changes that the reduced scheme cannot make are lost.

        Parameters
        ----------
        params : dict
            Shifts in units of the errors of the full scheme.

        Returns
        -------
        dict
            All parameters of the reduced scheme, in units of their errors there.
        """
        return self._get_flux_instance(exp).to_reduced_scheme(params)

    def __getitem__(self, exp_label):
        if exp_label not in self.supported_fluxes:
            raise KeyError("Supported fluxes are", self.supported_fluxes)
        return self.__getattribute__(exp_label)


class _FluxEntry(Flux):
    _quantities: List[str] = []

    def __init__(
        self,
        label: str,
        fl_spl: dict,
        jac_spl: dict,
        params: Parameters,
        debug: int,
        height_data: dict = None,
        linear_quantities: set = None,
    ) -> None:
        """
        Initialize a `_FluxEntry` object.

        Parameters
        ----------
        label : str
            The label of the flux entry.
        fl_spl : dict
            A dictionary of splines of the flux.
        jac_spl : dict
            A dictionary of splines of the jacobian.
        params : `Parameters`
            A `Parameters` object containing the parameters.
        debug : int
            The debug level.
        height_data : dict, optional
            Per-experiment height grid data ``{"height_grid_km": ...,
            "fl_spl": {ang: {hkey: {dk: spl}}},
            "jac_spl": {ang: {hkey: {pk: {dk: spl}}}}}``.
        linear_quantities : set, optional
            Quantities stored as linear (not log) splines. If None (old
            spline files), falls back to ``_pol`` suffix heuristic.
        """
        self.label = label
        self._fl_spl = fl_spl
        self._jac_spl = jac_spl
        self._params = params
        self._debug = debug
        self._height_data = height_data
        self._linear_quantities = linear_quantities
        assert self._fl_spl is not None, "Splines have to be initialized"
        assert self._jac_spl is not None, "Jacobians required for error estimate"
        self._spl_contains_average = "average" in self._fl_spl
        self._zenith_angles = [a for a in self._fl_spl.keys() if a != "average"]
        self._zenith_deg_arr = np.asarray([float(a) for a in self._zenith_angles])
        self._zenith_deg_arr.sort()
        self._zenith_cos_arr = np.cos(np.deg2rad(self._zenith_deg_arr))
        self._quantities = list(self._fl_spl[list(self._fl_spl.keys())[0]].keys())

    def _is_linear(self, quantity: str) -> bool:
        """Whether *quantity* was stored as a linear (not log) spline.

        New spline files carry an explicit ``linear_quantities`` set.
        Old files don't, so we fall back to the ``_pol`` suffix heuristic
        (ratios were log-stored in older releases).
        """
        if self._linear_quantities is not None:
            return quantity in self._linear_quantities
        # Fallback for old spline files: only _pol was linear
        return quantity.endswith("_pol")

    @property
    def zenith_angles(self) -> list:
        """
        Get the list of formatted zenith angles.

        Returns
        -------
        list
            The list of formatted zenith angles.
        """
        return [format_angle(a) for a in self._zenith_deg_arr]

    @contextmanager
    def _temporary_parameters(self, modified_params: dict):
        from copy import deepcopy

        if not modified_params:
            yield
        else:
            prev = deepcopy(self._params)
            pars = self._params
            for k in modified_params:
                if k not in pars.known_parameters:
                    raise KeyError(f"Cannot modify {k}, paramter unknown.")
                par_idx = pars.known_parameters.index(k)
                pars.values[par_idx] += pars.errors[par_idx] * modified_params[k]

            yield
            self._params = prev

    @contextmanager
    def _temporary_exclude_parameters(self, exclude_str):
        from copy import deepcopy

        if not exclude_str:
            yield
        else:
            prev = deepcopy(self._params)
            pars = self._params
            new_kp = []
            new_values = []
            keep_cov = []
            for ik, k in enumerate(pars.known_parameters):
                if (exclude_str == "GSF" and pars.groups[k] == "primary") or (
                    exclude_str != "GSF" and exclude_str in k
                ):
                    continue
                new_kp.append(k)
                new_values.append(pars.values[ik])
                keep_cov.append(ik)

            if pars._error_cov is not None:
                pars._error_cov = pars._error_cov[np.ix_(keep_cov, keep_cov)]
            if pars.cov is not None:
                pars.cov = np.take(np.take(pars.cov, keep_cov, axis=0), keep_cov, axis=1)
            pars.values = np.asarray(new_values)
            pars.known_parameters = new_kp

            assert pars.cov is None or pars.cov.shape[0] == len(
                pars.known_parameters
            ) == len(pars.values)

            yield

            self._params = prev
            assert pars.cov is None or pars.cov.shape[0] == len(
                pars.known_parameters
            ) == len(pars.values)

    @property
    def height_grid(self):
        """Return the height grid array (km) or None if not available."""
        if self._height_data is None:
            return None
        return self._height_data["height_grid_km"]

    @contextmanager
    def _at_height(self, height_km: float):
        """Temporarily rebind splines to the exact height level."""
        if self._height_data is None:
            raise ValueError(
                "No height grid in this spline file. "
                "Regenerate with a height-grid config."
            )
        height_grid = self._height_data["height_grid_km"]
        matches = np.where(height_grid == height_km)[0]
        if len(matches) == 0:
            raise ValueError(
                f"{height_km} km is not in the height grid. "
                f"Valid values: {list(height_grid)}. "
                "Inspect available values with flux.height_grid (on the Flux object) "
                "or flux_entry.height_grid (on a _FluxEntry object)."
            )
        ih = int(matches[0])
        hkey = f"h_{ih}"

        orig_fl_spl = self._fl_spl
        orig_jac_spl = self._jac_spl
        # Restructure from {ang: {hkey: {dk: spl}}} → {ang: {dk: spl}}
        self._fl_spl = {
            ang: self._height_data["fl_spl"][ang][hkey]
            for ang in orig_fl_spl
            if ang in self._height_data["fl_spl"]
            and hkey in self._height_data["fl_spl"][ang]
        }
        self._jac_spl = {
            ang: self._height_data["jac_spl"][ang][hkey]
            for ang in orig_jac_spl
            if ang in self._height_data["jac_spl"]
            and hkey in self._height_data["jac_spl"][ang]
        }
        try:
            yield
        finally:
            self._fl_spl = orig_fl_spl
            self._jac_spl = orig_jac_spl

    def _check_input(self, energy: Union[np.ndarray, float], quantity: str) -> None:
        """
        Check the validity of the input energy and quantity.

        Parameters
        ----------
        energy : float or np.ndarray
            The energy energy.
        quantity : str
            The quantity to be calculated.

        Raises
        ------
        AssertionError
            If the energy energy is out of range or if the quantity is unknown.
        """
        assert quantity in self._quantities, "Quantity must be one of {0}.".format(
            ", ".join(self._quantities)
        )
        domains = [
            np.exp(splines[quantity].get_knots()[[0, -1]])
            for splines in self._fl_spl.values()
            if quantity in splines
        ]
        lower = max(domain[0] for domain in domains)
        upper = min(domain[1] for domain in domains)
        # The knots are stored in log(E); allow for round-off when converting back.
        tolerance = 1e-12
        assert np.max(energy) <= upper * (1 + tolerance) and np.min(energy) >= lower * (
            1 - tolerance
        ), f"Energy out of range for {quantity}: {lower:g} - {upper:g} GeV"

    def _flux_from_spl(
        self,
        energy: Union[np.ndarray, float],
        zenith_deg: str,
        quantity: str,
        params: Dict[str, float],
    ) -> np.ndarray:
        """
        Calculate the flux based on spline representation.

        Parameters
        ----------
        energy : float or numpy.ndarray
            The grid of energies for which the flux is calculated.
        zenith_deg : str
            The zenith angle in degrees for which the flux is calculated.
        quantity : str
            The type of quantity for which the flux is calculated.
        params : Dict[str, float], optional
            The parameters for the flux calculation.
        """
        jac = self._jac_spl[zenith_deg]
        fl = self._fl_spl[zenith_deg]
        log_e = np.log(energy)
        with self._temporary_parameters(params):
            jac_sum = np.sum(
                [v * jac[dk][quantity](log_e) for (dk, v) in self._params],
                axis=0,
            )
        if self._is_linear(quantity):
            return (fl[quantity](log_e) + jac_sum).squeeze()
        return (np.exp(fl[quantity](log_e)) * (1 + jac_sum)).squeeze()

    def _flux_from_interp(
        self,
        energy: Union[np.ndarray, float],
        zenith_deg: Union[float, str, np.ndarray],
        quantity: str,
        params: Dict[str, float],
    ) -> np.ndarray:
        from scipy.interpolate import interp1d

        energy = np.atleast_1d(energy).astype("float64")
        zenith_darr = np.atleast_1d(zenith_deg).astype("float64")
        zenith_carr = np.cos(np.deg2rad(zenith_darr))

        idxmin, idxmax = self._interpolation_domain(zenith_darr)
        interp_array = np.zeros((idxmax - idxmin, len(energy)))
        for i, idx in enumerate(range(idxmin, idxmax)):
            interp_array[i, :] = self._flux_from_spl(
                energy, self.zenith_angles[idx], quantity, params
            )
        return interp1d(self._zenith_cos_arr[idxmin:idxmax], interp_array, axis=0)(
            zenith_carr
        ).T.squeeze()

    def _error_from_spl(
        self,
        energy: Union[np.ndarray, float],
        zenith_deg: Union[float, str, np.ndarray],
        quantity: str,
        only_hadronic: bool,
    ) -> np.ndarray:
        if self._params.cov is None:
            raise ValueError(
                "This library has no prior covariance yet; load a calibration "
                "to evaluate uncertainties or parameter shifts"
            )
        if self._debug > 2:
            print(
                f"Return {quantity} flux for {zenith_deg}, only_hadronic=",
                only_hadronic,
            )

        with self._temporary_exclude_parameters("GSF" if only_hadronic else None):
            jac = self._jac_spl[zenith_deg]

            jacfl = np.vstack(
                [
                    jac[par][quantity](np.log(energy))
                    for par in self._params.known_parameters
                ]
            ).T
            error = np.sqrt(np.diag(grid_cov(jacfl, self._params.cov)))
            if self._is_linear(quantity):
                return error.squeeze()
            return (
                np.exp(self._fl_spl[zenith_deg][quantity](np.log(energy))) * error
            ).squeeze()

    def _error_from_interp(
        self,
        energy: Union[np.ndarray, float],
        zenith_deg: Union[float, str, np.ndarray],
        quantity: str,
        only_hadronic: bool,
    ) -> np.ndarray:
        from scipy.interpolate import interp1d

        energy = np.atleast_1d(energy).astype("float64")
        zenith_darr = np.atleast_1d(zenith_deg).astype("float64")
        zenith_carr = np.cos(np.deg2rad(zenith_darr))

        idxmin, idxmax = self._interpolation_domain(zenith_darr)
        interp_array = np.zeros((idxmax - idxmin, len(energy)))
        for i, idx in enumerate(range(idxmin, idxmax)):
            interp_array[i, :] = self._error_from_spl(
                energy, self.zenith_angles[idx], quantity, only_hadronic
            )
        return interp1d(self._zenith_cos_arr[idxmin:idxmax], interp_array, axis=0)(
            zenith_carr
        ).T.squeeze()

    def _interpolation_domain(
        self, zenith_angles_deg: Union[float, np.ndarray]
    ) -> Tuple[int, int]:
        """Return the indices of `_zenith_deg_arr` that correspond to
        the requested `zenith_angles_deg`

        Args:
            zenith_angles_deg (float or np.ndarray): Zenith angles in degrees

        Returns:
            Tuple[int, int]: The indices of `_zenith_deg_arr` that correspond
            to the requested `zenith_angles_deg`
        """
        zenith_angles_deg = np.atleast_1d(zenith_angles_deg).astype(float)
        if not np.all(np.diff(zenith_angles_deg) >= 0):
            raise ValueError("Requested angles must be sorted in ascending order.")
        if np.min(zenith_angles_deg) < np.min(self._zenith_deg_arr) or np.max(
            zenith_angles_deg
        ) > np.max(self._zenith_deg_arr):
            raise ValueError(
                "Requested zenith angles must be within the range {0} - {1}".format(
                    format_angle(self._zenith_deg_arr[0]),
                    format_angle(self._zenith_deg_arr[-1]),
                )
            )
        if len(self._zenith_angles) < 2:
            raise ValueError("Zenith angle array must have at least two elements.")

        idxmin = np.digitize(np.min(zenith_angles_deg), self._zenith_deg_arr) - 1
        idxmax = min(
            len(self._zenith_deg_arr),
            np.digitize(np.max(zenith_angles_deg), self._zenith_deg_arr) + 1,
        )
        assert self._zenith_deg_arr[idxmax - 1] >= np.max(zenith_angles_deg)
        if idxmax - idxmin < 2:
            idxmax += 1
            if idxmax > len(self._zenith_deg_arr):
                idxmin -= 1
                idxmax -= 1
        return idxmin, idxmax

    def flux(
        self,
        energy: Union[float, np.ndarray],
        zenith_deg: Union[float, str, np.ndarray],
        quantity: str,
        params: Dict[str, float] = {},
        height_km: Optional[float] = None,
    ) -> Union[float, np.ndarray]:
        """
        Compute the flux at the given energy energy, zenith angle, and quantity.

        Parameters
        ----------
        energy : float or np.ndarray
            The energy energy in units of GeV.
        zenith_deg : float or str or list of float
            The zenith angle in degrees. If "average", the average flux over all
            zenith angles will be returned.
        quantity : str
            The type of flux to be returned.
        params : Dict[str, float], optional
            A dictionary of parameter values to shift daemonflux off the baseline.
        height_km : float, optional
            Altitude in km at which to evaluate the flux. Requires a spline file
            generated with a height grid. If None, returns the surface flux.

        Returns
        -------
        float or np.ndarray
            The flux multiplied by E^3 in units of GeV^2/(cm^2 s sr).

        Raises
        ------
        Exception
            If `zenith_deg` is "average" but splines do not contain average flux.
        """
        if height_km is not None:
            with self._at_height(height_km):
                return self.flux(energy, zenith_deg, quantity, params)

        self._check_input(energy, quantity)
        # handle the case where the zenith angle is "average"
        if isinstance(zenith_deg, str) and zenith_deg == "average":
            if not self._spl_contains_average:
                raise Exception("Splines do not contain average flux")
            return self._flux_from_spl(energy, zenith_deg, quantity, params)

        # handle the case where the zenith angle is a single value or an array
        if not is_iterable(zenith_deg) and float(zenith_deg) in self._zenith_deg_arr:
            return self._flux_from_spl(
                energy, format_angle(float(zenith_deg)), quantity, params
            )
        else:
            return self._flux_from_interp(energy, zenith_deg, quantity, params)

    def error(
        self,
        energy: Union[float, np.ndarray],
        zenith_deg: Union[float, str],
        quantity: str,
        only_hadronic: bool = False,
        height_km: Optional[float] = None,
    ) -> Union[float, np.ndarray]:
        """
        Return the error of the flux estimation for the given parameters.

        The error is multiplied by E^3 in units of GeV^2/(cm^2 s sr).

        Parameters
        ----------
        energy : float or np.ndarray
            The energy energy for which to compute the error.
        zenith_deg : float or str
            The zenith angle in degrees. If a string, it must be "average".
        quantity : str
            The quantity to compute the error for.
        only_hadronic : bool, optional
            Whether to only include the hadronic error, excluding the cosmic ray flux
            error, by default False.
        height_km : float, optional
            Altitude in km at which to evaluate the error. Requires a spline file
            generated with a height grid. If None, returns the surface error.

        Returns
        -------
        float or np.ndarray
            The error of the flux estimation.

        Raises
        ------
        Exception
            If `zenith_deg` is "average" but splines do not contain average flux.
        """
        if height_km is not None:
            with self._at_height(height_km):
                return self.error(energy, zenith_deg, quantity, only_hadronic)

        self._check_input(energy, quantity)

        # handle the case where the zenith angle is "average"
        if isinstance(zenith_deg, str) and zenith_deg == "average":
            if not self._spl_contains_average:
                raise Exception("Splines do not contain average flux")
            return self._error_from_spl(energy, zenith_deg, quantity, only_hadronic)

        # handle the case where the zenith angle is a single value or an array
        if not is_iterable(zenith_deg) and float(zenith_deg) in self._zenith_deg_arr:
            return self._error_from_spl(
                energy, format_angle(zenith_deg), quantity, only_hadronic
            )
        else:
            return self._error_from_interp(energy, zenith_deg, quantity, only_hadronic)

    @property
    def quantities(self) -> List[str]:
        """Quantities this entry evaluates."""
        return list(self._quantities)

    @property
    def covariance(self) -> np.ndarray:
        """Covariance of the parameters (calibration posterior or prior), with rows
        in ``parameter_names`` order; the rows of ``gradient``. None without one.
        It is the covariance of ``chi2`` and includes the extra flux error, if any."""
        return None if self._params.cov is None else self._params.cov.copy()

    @property
    def parameter_names(self) -> List[str]:
        """Names of the parameters that carry uncertainty, in covariance order."""
        return list(self._params.known_parameters)

    def chi2(self, params={}):
        """
        Returns the chi-square value of the parameters.

        Parameters
        ----------
        params: dict
            Dictionary of modified parameters

        Returns
        -------
        numpy.ndarray
            Chi-square value associated with params
        """
        with self._temporary_parameters(params):
            return self._params.chi2

    def _scheme_vector(self, params, names):
        """Shifts of the dict ``params`` as a vector in the order ``names``."""
        unknown = [name for name in params if name not in names]
        if unknown:
            raise KeyError(f"Not in this parameter scheme: {unknown}")
        return np.array([params.get(name, 0.0) for name in names], dtype=float)

    def _schemes(self):
        """Data to translate between the schemes, see ``Parameters``."""
        if self._params.schemes is None:
            raise ValueError("This library has only one parameter scheme")
        return self._params.schemes

    def to_full_scheme(self, params):
        """Shifts of the reduced scheme in the full one, see ``Flux.to_full_scheme``."""
        data = self._schemes()
        cov, shifts = data["cov"], data["shifts"]
        reduced_cov = cov + shifts @ shifts.T
        values = self._scheme_vector(params, data["names"]) * np.sqrt(np.diag(reduced_cov))
        # Most probable (main, extra) with main + shifts @ extra = values
        weights = np.linalg.solve(reduced_cov, values)
        main = cov @ weights / np.sqrt(np.diag(cov))
        extra = shifts.T @ weights
        names = data["names"] + data["extra_names"]
        return dict(zip(names, np.concatenate([main, extra]).tolist()))

    def to_reduced_scheme(self, params):
        """Shifts of the full scheme in the reduced one, see ``Flux.to_reduced_scheme``."""
        data = self._schemes()
        cov, shifts = data["cov"], data["shifts"]
        vector = self._scheme_vector(params, data["names"] + data["extra_names"])
        n_main = len(data["names"])
        values = vector[:n_main] * np.sqrt(np.diag(cov)) + shifts @ vector[n_main:]
        values = values / np.sqrt(np.diag(cov + shifts @ shifts.T))
        return dict(zip(data["names"], values.tolist()))


class _ResponseEntry(_FluxEntry):
    """Evaluator for one profile of a version-2 response file.

    Species are tabulated; sums and ratios are formed from them, with
    uncertainties propagated through the exact gradient of each quantity.
    """

    def __init__(self, label, angles, derived, model, params, debug) -> None:
        self.label = label
        self._tables = angles
        self._derived = derived
        self._model = model
        self._params = params
        self._debug = debug
        self._height_data = None
        self._linear_quantities = None
        self._fl_spl = angles
        self._jac_spl = angles
        self._spl_contains_average = "average" in angles
        self._zenith_angles = [a for a in angles if a != "average"]
        self._zenith_deg_arr = np.sort(np.asarray([float(a) for a in self._zenith_angles]))
        self._zenith_cos_arr = np.cos(np.deg2rad(self._zenith_deg_arr))
        species = set.intersection(*(set(t) for t in angles.values()))
        self._species = sorted(species)
        self._quantities = self._species + [
            q
            for q, (num, den) in derived.items()
            if set(num) | set(den or {}) <= species and q not in species
        ]
        self._index = {name: i for i, name in enumerate(model.names)}

    def _terms(self, quantity):
        if quantity in self._species:
            return {quantity: 1.0}, None
        return self._derived[quantity]

    def _check_input(self, energy, quantity) -> None:
        assert quantity in self._quantities, (
            f"Quantity must be one of {', '.join(self._quantities)}."
        )
        num, den = self._terms(quantity)
        names = set(num) | set(den or {})
        lower = max(t[s].domain[0] for t in self._tables.values() for s in names)
        upper = min(t[s].domain[1] for t in self._tables.values() for s in names)
        tolerance = 1e-12
        assert np.max(energy) <= upper * (1 + tolerance) and np.min(energy) >= lower * (
            1 - tolerance
        ), f"Energy out of range for {quantity}: {lower:g} - {upper:g} GeV"

    def _theta(self):
        """Parameter values in model order (zero for parameters not in ``_params``)."""
        names = self._params.known_parameters
        if names is not getattr(self, "_theta_names", None):
            self._theta_names = names
            self._theta_rows = np.array([self._index[n] for n in names], dtype=int)
        theta = np.zeros(len(self._model.names))
        theta[self._theta_rows] = self._params.values
        return theta

    def _evaluate(self, energy, zenith_deg, quantity, gradient=False):
        """Quantity and, optionally, its gradient over all file parameters."""
        log_e = np.log(np.atleast_1d(np.asarray(energy, dtype=float)))
        tables = self._tables[zenith_deg]
        theta = self._theta()
        num, den = self._terms(quantity)

        def combine(weights):
            total, grad = 0.0, 0.0
            for species, w in weights.items():
                f, g = self._model.evaluate(tables[species], log_e, theta, gradient)
                total = total + w * f
                if gradient:
                    grad = grad + w * g
            return total, grad

        n, gn = combine(num)
        if den is None:
            return n, gn
        d, gd = combine(den)
        value = n / d
        if not gradient:
            return value, None
        return value, (gn * d - n * gd) / d**2

    def _flux_from_spl(self, energy, zenith_deg, quantity, params):
        with self._temporary_parameters(params):
            value, _ = self._evaluate(energy, zenith_deg, quantity)
        return np.asarray(value).squeeze()

    def _error_from_spl(self, energy, zenith_deg, quantity, only_hadronic):
        if self._params.cov is None:
            raise ValueError(
                "This library has no prior covariance yet; load a calibration "
                "to evaluate uncertainties or parameter shifts"
            )
        with self._temporary_exclude_parameters("GSF" if only_hadronic else None):
            _, grad = self._evaluate(energy, zenith_deg, quantity, gradient=True)
            rows = [self._index[p] for p in self._params.known_parameters]
            g = grad[rows]
            variance = np.einsum("pe,pq,qe->e", g, self._params.error_cov, g)
            extra = grad[[self._index[p] for p in self._params.extra_names]]
            variance = variance + np.sum(extra**2, axis=0)
        return np.sqrt(variance).squeeze()

    def gradient(self, energy, zenith_deg, quantity):
        """d quantity / d parameter at the current values, one row per parameter.

        Rows follow ``params.known_parameters``. ``zenith_deg`` must be a
        tabulated angle.
        """
        angle = zenith_deg if isinstance(zenith_deg, str) else format_angle(zenith_deg)
        self._check_input(energy, quantity)
        _, grad = self._evaluate(energy, angle, quantity, gradient=True)
        return grad[[self._index[p] for p in self._params.known_parameters]]
