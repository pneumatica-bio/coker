use coker_bytecode::{BytecodeProfile, EmbeddedQpProfile, IoInspection, ValidatedArtifact};
use pyo3::{
    prelude::*,
    types::{PyBytes, PyDict},
};

fn io<'py>(
    py: Python<'py>,
    specs: impl Iterator<Item = IoInspection>,
) -> PyResult<Vec<Bound<'py, PyDict>>> {
    specs
        .map(|s| {
            let d = PyDict::new(py);
            d.set_item("index", s.index)?;
            d.set_item("flat_offset", s.flat_offset)?;
            d.set_item("length", s.length)?;
            d.set_item("name", s.name)?;
            Ok(d)
        })
        .collect()
}

pub fn render<'py>(
    py: Python<'py>,
    artifact: ValidatedArtifact<'_>,
) -> PyResult<Bound<'py, PyDict>> {
    let view = artifact.inspection();
    let result = PyDict::new(py);
    result.set_item("inputs", io(py, view.inputs())?)?;
    result.set_item("outputs", io(py, view.outputs())?)?;
    result.set_item("workspace_bytes", view.workspace_requirements().byte_len)?;
    result.set_item(
        "workspace_alignment",
        view.workspace_requirements().alignment,
    )?;
    result.set_item(
        "profile",
        match view.profile() {
            BytecodeProfile::Standard => "standard",
            BytecodeProfile::Autodiff => "autodiff",
        },
    )?;
    result.set_item("format_magic", PyBytes::new(py, &view.format_magic()))?;
    result.set_item("format_version", view.format_version())?;
    result.set_item("archive_alignment", view.archive_alignment())?;
    result.set_item("entry_point", view.entry_point())?;
    result.set_item("qp_execution_capacity", view.qp_execution_capacity())?;
    result.set_item("persistent_qp_state", view.persistent_qp_state())?;
    let caps = view.capabilities();
    let capabilities = PyDict::new(py);
    capabilities.set_item("ordinary", caps.ordinary)?;
    capabilities.set_item("internal_calls", caps.internal_calls)?;
    capabilities.set_item("embedded_qp_ldl", caps.embedded_qp_ldl)?;
    capabilities.set_item("autodiff", caps.autodiff)?;
    capabilities.set_item("qp_autodiff", caps.qp_autodiff)?;
    result.set_item("capabilities", capabilities)?;
    let mut qps = Vec::new();
    for q in view.qps() {
        let d = PyDict::new(py);
        d.set_item("executable_id", q.executable_id)?;
        d.set_item("layer_index", q.layer_index)?;
        d.set_item("abi_version", q.abi_version())?;
        d.set_item("plan_version", q.plan_version())?;
        d.set_item(
            "profile",
            match q.profile() {
                EmbeddedQpProfile::QpV4EmbeddedLdl => "qp_v4_embedded_ldl",
            },
        )?;
        d.set_item(
            "direct_output_nodes",
            q.layer
                .direct_output_nodes
                .iter()
                .map(|n| n.to_native())
                .collect::<Vec<_>>(),
        )?;
        let s = q.settings();
        let settings = PyDict::new(py);
        settings.set_item("termination_tolerance", s.termination_tolerance)?;
        settings.set_item("max_iterations", s.max_iterations)?;
        settings.set_item("pmm_enabled", s.pmm_enabled)?;
        settings.set_item("pmm_delta", s.pmm_delta)?;
        settings.set_item("pmm_rho", s.pmm_rho)?;
        settings.set_item("pmm_delta_min", s.pmm_delta_min)?;
        settings.set_item("pmm_rho_min", s.pmm_rho_min)?;
        settings.set_item("ldl_pivot_tolerance", s.ldl_pivot_tolerance)?;
        settings.set_item("warm_start", s.warm_start)?;
        d.set_item("settings", settings)?;
        qps.push(d);
    }
    result.set_item("qps", qps)?;
    Ok(result)
}
