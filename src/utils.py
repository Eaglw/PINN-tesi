"""Compatibility facade re-exporting data, plotting, and I/O helpers."""

from src.data import (
    assert_fp64_integrity,
    build_dataset_tag,
    convert_to_fp32,
    convert_to_fp64,
    load_data,
    parse_dataset_metadata,
    resolve_dataset_path,
    weighted_mse,
)
from src.io_utils import (
    get_optimal_chunk_size,
    launch_tensorboard_server,
    tee_stdout_to_file,
    update_inverse_benchmarks_database,
)
from src.plotting import (
    SimpleHistory,
    generate_all_diagnostics,
    plot_fields,
    plot_high_stress_regions,
)

__all__ = [
    "SimpleHistory",
    "assert_fp64_integrity",
    "build_dataset_tag",
    "convert_to_fp32",
    "convert_to_fp64",
    "generate_all_diagnostics",
    "get_optimal_chunk_size",
    "launch_tensorboard_server",
    "load_data",
    "parse_dataset_metadata",
    "plot_fields",
    "plot_high_stress_regions",
    "resolve_dataset_path",
    "tee_stdout_to_file",
    "update_inverse_benchmarks_database",
    "weighted_mse",
]
