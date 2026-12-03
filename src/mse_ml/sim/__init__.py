"""Stage 3 simulation package: ASE modeling, uMLIP relaxation/MD, analysis, and fine-tuning."""

from .analysis import (
    analyze_stage3_md,
    compute_msd_and_diffusion,
    compute_rdf,
    plot_stage3_md_analysis,
    unwrap_trajectory,
)
from .finetune import (
    build_mace_finetune_command,
    evaluate_calculator_on_extxyz,
    generate_toy_reference_dataset,
    parse_mace_training_metrics,
    plot_finetune_validation,
    run_stage3_finetune,
    validate_extxyz_contract,
)
from .md import run_nve_md, run_nvt_md, run_stage3_md
from .relax import (
    RelaxationResult,
    build_mace_calculator,
    compute_cu_vacancy_formation_energy,
    relax_structure,
    run_stage3_relaxation,
)
from .structures import (
    StructureAudit,
    audit_structure,
    build_bulk_supercell,
    build_fcc111_slab,
    build_li3ocl_supercell,
    build_stage3_structures,
    export_cif,
    make_li3ocl_schottky_defect,
    make_substitutional_defect,
    make_vacancy_defect,
)

__all__ = [
    "RelaxationResult",
    "StructureAudit",
    "analyze_stage3_md",
    "audit_structure",
    "build_bulk_supercell",
    "build_fcc111_slab",
    "build_li3ocl_supercell",
    "build_mace_calculator",
    "build_mace_finetune_command",
    "build_stage3_structures",
    "compute_cu_vacancy_formation_energy",
    "compute_msd_and_diffusion",
    "compute_rdf",
    "evaluate_calculator_on_extxyz",
    "export_cif",
    "generate_toy_reference_dataset",
    "make_li3ocl_schottky_defect",
    "make_substitutional_defect",
    "make_vacancy_defect",
    "parse_mace_training_metrics",
    "plot_finetune_validation",
    "plot_stage3_md_analysis",
    "relax_structure",
    "run_nve_md",
    "run_nvt_md",
    "run_stage3_finetune",
    "run_stage3_md",
    "run_stage3_relaxation",
    "unwrap_trajectory",
    "validate_extxyz_contract",
]
