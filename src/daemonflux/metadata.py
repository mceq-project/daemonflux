"""Optional, versioned metadata for response libraries and their calibrations."""

import hashlib

import numpy as np


def file_sha256(path):
    """Return the identity of a spline artifact without loading it into memory."""
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_metadata(metadata, names):
    """Validate the optional sixth spline payload item; preserve legacy files."""
    if metadata is None:
        return None
    if not isinstance(metadata, dict) or metadata.get("schema_version") != 1:
        raise ValueError("Unsupported spline metadata schema")
    parameters = metadata.get("parameters", [])
    if not all(isinstance(p, dict) for p in parameters):
        raise ValueError("Parameter metadata must contain dictionaries")
    labels = [p.get("name") for p in parameters]
    if labels != list(names) or len(set(labels)) != len(labels):
        raise ValueError("Metadata parameter order must match the spline payload")
    for parameter in parameters:
        if parameter.get("group") not in ("hadronic", "primary"):
            raise ValueError("Each parameter needs a hadronic or primary group")
        if parameter.get("units") not in ("fractional", "sigma"):
            raise ValueError("Each parameter needs fractional or sigma units")
    return metadata


def validate_covariance(covariance, size):
    """Accept an absent prior, or a finite symmetric positive-semidefinite matrix."""
    if covariance is None:
        return None
    cov = np.asarray(covariance, dtype=float)
    if cov.shape != (size, size) or not np.isfinite(cov).all():
        raise ValueError("Parameter covariance has invalid shape or values")
    if not np.allclose(cov, cov.T, rtol=1e-10, atol=1e-14):
        raise ValueError("Parameter covariance must be symmetric")
    scale = max(float(np.max(np.abs(cov))), np.finfo(float).tiny)
    if np.linalg.eigvalsh(cov).min(initial=0) < -1e-10 * scale:
        raise ValueError("Parameter covariance must be positive semidefinite")
    return cov.copy()


def validate_extra_error(calibration, covariance, is_extra, shape):
    """Check the extra flux error of a calibration and return its ``extra_shifts``.

    Response files with parameters of the group ``extra`` need a calibration that
    lists them with value 0, unit variance and no correlations, and that has the
    entry ``extra_shifts``: the shift of the other (main) parameters that changes
    the flux most like 1 sigma of each extra parameter.

    Parameters
    ----------
    calibration : dict
        Content of the calibration file.
    covariance : np.ndarray
        Covariance of all parameters, shape (n_params, n_params).
    is_extra : np.ndarray of bool
        Marks the extra parameters, shape (n_params,).
    shape : tuple of int
        Number of main and of extra parameters in the response files.

    Returns
    -------
    np.ndarray
        ``extra_shifts``, of the given shape, in the units of the main parameters.
    """
    shifts = calibration.get("extra_shifts")
    if shifts is None:
        raise ValueError(
            "These response files have an extra flux error, but the calibration has "
            "no extra_shifts: chi2 would ignore that error"
        )
    shifts = np.asarray(shifts, dtype=float)
    if shifts.shape != shape or not np.all(np.isfinite(shifts)):
        raise ValueError(f"extra_shifts must be finite and have the shape {shape}")
    if not np.allclose(covariance[is_extra], np.eye(len(is_extra))[is_extra]):
        raise ValueError("Extra parameters must be independent and have unit variance")
    return shifts


def validate_calibration_parameters(calibration, names, required=False):
    """Bind a calibration to the parameter set by name, number and position.

    A calibration is a fit of the physics parameters, so it applies to every
    response library with the same parameter vector, whatever sites or
    quantities that library tabulates. The first ``len(names)`` entries of
    ``cov_params`` must equal ``names`` in order, and a stored parameter
    ``number`` must equal that position. Nuisance parameters may follow.
    Any ``spline_sha256`` entry is provenance only.
    """
    if not required:
        return
    names = list(names)
    order = list(calibration.get("cov_params", []))
    if order[: len(names)] != names:
        raise ValueError(
            "The calibration was fitted with different parameters: the first "
            "cov_params entries must be the library parameters, in the same order"
        )
    params = calibration.get("params", {})
    for position, name in enumerate(names):
        number = params.get(name, {}).get("number", position)
        if number != position:
            raise ValueError(
                f"Calibration parameter {name} has number {number}, not {position}"
            )
