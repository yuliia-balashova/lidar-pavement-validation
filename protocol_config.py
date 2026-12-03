"""Reject edits to descriptive fields fixed by the published protocol.

These are not a general parameterised pavement-processing implementation.  Values
used as literals by the geometry/model code must remain explicit and cannot be
silently changed in a JSON file.  Other implemented parameters remain adjustable.
"""

FIXED_GEOMETRY = {
    'patch_length_m': 2.0, 'patch_width_m': 4.0,
    'lower_surface_cell_m': .25, 'lower_surface_tolerance_m': .06,
    'minimum_points': 128, 'profile_bin_m': .1,
    'profile_elevation_quantile': .2, 'profile_valid_fraction': .95,
    'guard_width_m': 1.0, 'guard_valid_fraction': .8,
    'guard_max_jump_m': .04, 'guard_max_abs_slope': .12,
    'core_bin_m': .2, 'core_valid_fraction': .95,
    'core_span_max_m': .12, 'core_span_pass_fraction': .95,
    'core_iqr_max_m': .08, 'core_iqr_pass_fraction': .9,
    'component_width_range_m': [.25, 2.5], 'point_budgets': [128, 512],
}
FIXED_ARCHITECTURE = {
    'local_MLP': [6, 16, 24], 'global_MLP': [27, 32, 48],
    'head_hidden': 32, 'outputs': 4,
}
_GEOMETRY_DESCRIPTIONS = {'version', 'status', 'coordinate_frame', 'note'}


def _validate_fixed(cfg, fixed, kind):
    for key, expected in fixed.items():
        if key not in cfg or cfg[key] != expected:
            raise ValueError(f'{kind} field {key!r} is fixed at {expected!r} by this '
                             'implementation; editing its configuration value is unsupported.')


def validate_geometry(cfg):
    _validate_fixed(cfg, FIXED_GEOMETRY, 'Geometry')


def validate_architecture(cfg):
    _validate_fixed(cfg, FIXED_ARCHITECTURE, 'Neural architecture')


def require_matching_geometry(actual, expected):
    """Prevent assembly with a different effective reference/preprocessing config."""
    validate_geometry(actual)
    validate_geometry(expected)
    keys = (set(actual) | set(expected)) - _GEOMETRY_DESCRIPTIONS
    mismatched = sorted(k for k in keys if actual.get(k) != expected.get(k))
    if mismatched:
        raise ValueError('Raw checkpoints and assembled geometry configuration differ: '
                         + ', '.join(mismatched)
                         + '. Use matching effective settings before assembling.')
