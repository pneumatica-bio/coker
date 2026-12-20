//! Malformed archives for acceptance tests, never included in standard wheels.
//!
//! Every address below comes from a fully validated, immutable aligned archive.
//! Mutations affect a separate owned buffer; no archived reference observes them.

use coker_bytecode::{
    ArchivedLayer, ArtifactLoadError, ArtifactValidationKind, AutodiffBytecodeModule,
    AutodiffLayout, BytecodeModule, ValidatedArtifact,
};
use pyo3::exceptions::{PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use rkyv::rancor::Error as RkyvError;
use rkyv::util::AlignedVec;
use std::mem::size_of_val;

#[derive(Clone, Copy)]
enum Rejection {
    Truncated,
    Magic,
    Version,
    Header,
    Archive,
    Semantics(ArtifactValidationKind),
}

impl Rejection {
    fn matches(self, error: &ArtifactLoadError) -> bool {
        match (self, error) {
            (Self::Truncated, ArtifactLoadError::TruncatedHeader { .. })
            | (Self::Magic, ArtifactLoadError::UnsupportedFormat { .. })
            | (Self::Version, ArtifactLoadError::UnsupportedVersion { .. })
            | (Self::Header, ArtifactLoadError::Header { .. })
            | (Self::Archive, ArtifactLoadError::ArchiveStructure { .. }) => true,
            (Self::Semantics(expected), ArtifactLoadError::Semantics { kind, .. }) => {
                expected == *kind
            }
            _ => false,
        }
    }
}

fn unsupported(kind: &str, requirement: &str) -> PyErr {
    PyValueError::new_err(format!("mutation {kind:?} requires {requirement}"))
}

fn unknown_kind(kind: &str) -> PyErr {
    PyValueError::new_err(format!("unsupported invalid artifact kind {kind:?}"))
}

pub(super) fn aligned_copy(data: &[u8]) -> AlignedVec {
    let mut bytes = AlignedVec::<16>::with_capacity(data.len());
    bytes.extend_from_slice(data);
    bytes
}

struct Mutation<'a> {
    source: &'a [u8],
    bytes: AlignedVec,
}

impl<'a> Mutation<'a> {
    fn new(source: &'a [u8]) -> Self {
        Self {
            source,
            bytes: aligned_copy(source),
        }
    }

    fn field_range<T>(&self, field: &T) -> PyResult<std::ops::Range<usize>> {
        let start = (field as *const T as usize)
            .checked_sub(self.source.as_ptr() as usize)
            .ok_or_else(|| PyRuntimeError::new_err("field is not in the source archive"))?;
        let end = start
            .checked_add(size_of_val(field))
            .filter(|end| *end <= self.source.len())
            .ok_or_else(|| PyRuntimeError::new_err("field exceeds the source archive"))?;
        Ok(start..end)
    }

    fn field<T>(&mut self, field: &T, value: &[u8]) -> PyResult<()> {
        let range = self.field_range(field)?;
        if range.len() != value.len() {
            return Err(PyRuntimeError::new_err(
                "mutation does not match archived field width",
            ));
        }
        self.bytes[range].copy_from_slice(value);
        Ok(())
    }

    fn copy_field<T>(&mut self, field: &T, source: &T) -> PyResult<()> {
        let range = self.field_range(source)?;
        self.field(field, &self.source[range])
    }

    fn corrupt_structure<T>(&mut self, field: &T) -> PyResult<()> {
        let range = self.field_range(field)?;
        // Corrupt the entire typed ArchivedVec descriptor, not a guessed pointer
        // or length offset. Its impossible pointer/length fails rkyv validation.
        self.bytes[range].fill(0xff);
        Ok(())
    }

    fn rewrite_autodiff_metadata(
        &mut self,
        artifact: ValidatedArtifact<'_>,
        kind: &str,
    ) -> PyResult<()> {
        let layout = artifact
            .autodiff_layout()
            .ok_or_else(|| unsupported(kind, "the autodiff profile"))?;
        layout
            .qp
            .as_ref()
            .ok_or_else(|| unsupported(kind, "QP derivative metadata"))?;
        // Deserialize only fully validated archived types. Owned transforms let
        // rkyv encode changed options/vector lengths without assuming their ABI.
        let mut owned = AutodiffBytecodeModule {
            module: rkyv::deserialize::<BytecodeModule, RkyvError>(artifact.module())
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?,
            layout: rkyv::deserialize::<AutodiffLayout, RkyvError>(layout)
                .map_err(|error| PyRuntimeError::new_err(error.to_string()))?,
        };
        match kind {
            "autodiff_qp_missing" => owned.layout.qp = None,
            "autodiff_qp_plan_count" => owned.layout.qp.as_mut().unwrap().plans.clear(),
            "autodiff_qp_duplicate" => {
                let plans = &mut owned.layout.qp.as_mut().unwrap().plans;
                let first = plans
                    .first()
                    .ok_or_else(|| unsupported(kind, "a QP derivative plan"))?
                    .clone();
                plans.push(first);
            }
            _ => unreachable!(),
        }
        // Intentionally use rkyv serialization, not the production encoder
        // (which correctly refuses to encode invalid semantics). Preserve the
        // real format header and its canonical payload alignment.
        let payload = rkyv::to_bytes::<RkyvError>(&owned)
            .map_err(|error| PyRuntimeError::new_err(error.to_string()))?;
        let alignment = usize::from(u16::from_le_bytes([self.source[10], self.source[11]]));
        let payload_start = 16usize.next_multiple_of(alignment);
        let mut bytes = AlignedVec::<16>::with_capacity(payload_start + payload.len());
        bytes.extend_from_slice(&self.source[..payload_start]);
        bytes.extend_from_slice(&payload);
        self.bytes = bytes;
        Ok(())
    }
}

/// Returns a genuine invalid artifact of the requested safe-loader error class.
/// Unsupported kinds, profiles and absent source features are explicit errors.
///
/// Header/structure kinds: truncated, magic, version, header, archive.
/// Ordinary kinds: range, call, call_cycle (calls require an Evaluate layer).
/// QP kinds: qp_plan, qp_plan_version, qp_permutation, qp_kkt_slot, qp_symbolic,
/// qp_numeric_overlap, qp_retained_overlap, qp_state, qp_output_overlap.
/// Autodiff kinds: autodiff_primal, autodiff_primal_length, autodiff_tangent,
/// autodiff_tape, autodiff_tape_offset, autodiff_alignment,
/// autodiff_region_alignment, autodiff_bounds, autodiff_overlap.
/// QP autodiff kinds: autodiff_qp_scratch, autodiff_qp_overlap,
/// autodiff_qp_bounds, autodiff_qp_overflow, autodiff_qp_identity,
/// autodiff_qp_executable, autodiff_qp_active_tolerance,
/// autodiff_qp_pivot_tolerance, autodiff_qp_index, autodiff_qp_missing,
/// autodiff_qp_plan_count, autodiff_qp_duplicate.
#[pyfunction]
pub(crate) fn _test_invalid_artifact<'py>(
    py: Python<'py>,
    data: &[u8],
    kind: &str,
) -> PyResult<Bound<'py, PyBytes>> {
    let source = aligned_copy(data);
    let artifact = ValidatedArtifact::validate(&source).map_err(|error| {
        PyValueError::new_err(format!("source must be a valid artifact: {error}"))
    })?;
    let module = artifact.module();
    let mut mutation = Mutation::new(&source);
    let rejection = match kind {
        "truncated" => {
            mutation.bytes.resize(15, 0);
            Rejection::Truncated
        }
        "magic" => {
            mutation.bytes[..8].copy_from_slice(b"INVALID!");
            Rejection::Magic
        }
        "version" => {
            let version = artifact.inspection().format_version().wrapping_add(1);
            mutation.bytes[8..10].copy_from_slice(&version.to_le_bytes());
            Rejection::Version
        }
        "header" => {
            // Canonical header payload-alignment field, independent of rkyv.
            mutation.bytes[10..12].copy_from_slice(&0u16.to_le_bytes());
            Rejection::Header
        }
        "archive" => {
            mutation.corrupt_structure(&module.executables)?;
            Rejection::Archive
        }
        "range" => {
            let program = module.entry_program().expect("validated entry");
            let offset = program
                .input_specs
                .first()
                .map(|spec| &spec.workspace_offset)
                .or_else(|| {
                    program
                        .output_specs
                        .first()
                        .map(|spec| &spec.workspace_offset)
                })
                .ok_or_else(|| unsupported(kind, "a program with public IO"))?;
            mutation.field(offset, &u32::MAX.to_le_bytes())?;
            Rejection::Semantics(ArtifactValidationKind::Ordinary)
        }
        "call" | "call_cycle" => {
            let (id, call) = module
                .programs()
                .find_map(|(id, program)| {
                    program
                        .intermediate_layers
                        .iter()
                        .find_map(|layer| match layer {
                            ArchivedLayer::Evaluate(call) => Some((id, call)),
                            _ => None,
                        })
                })
                .ok_or_else(|| unsupported(kind, "an ordinary Evaluate layer"))?;
            let target = if kind == "call_cycle" { id } else { u16::MAX };
            mutation.field(&call.callee_function_id, &target.to_le_bytes())?;
            Rejection::Semantics(ArtifactValidationKind::Ordinary)
        }
        kind if kind.starts_with("qp_") => {
            let qp = artifact
                .inspection()
                .qps()
                .next()
                .ok_or_else(|| unsupported(kind, "a QP layer"))?
                .layer;
            let plan = &qp.solver_plan;
            match kind {
                "qp_plan" => mutation.field(&plan.abi_version, &0u16.to_le_bytes())?,
                "qp_plan_version" => mutation.field(&plan.version, &0u16.to_le_bytes())?,
                "qp_permutation" | "qp_kkt_slot" | "qp_symbolic" => {
                    let (slots, requirement, value) = match kind {
                        "qp_permutation" => (&plan.amd_inverse, "a nonempty AMD inverse", u32::MAX),
                        "qp_kkt_slot" => {
                            (&plan.ldl_plan.p_to_kkt, "a nonempty P-to-KKT map", u32::MAX)
                        }
                        _ => (
                            &plan.ldl_plan.symbolic_l.etree,
                            "a nonempty elimination tree",
                            0,
                        ),
                    };
                    let slot = slots
                        .first()
                        .ok_or_else(|| unsupported(kind, requirement))?;
                    mutation.field(slot, &value.to_le_bytes())?;
                }
                "qp_numeric_overlap" => {
                    if plan.p_values_len.to_native() == 0 || plan.linear_len.to_native() == 0 {
                        return Err(unsupported(kind, "nonempty P and linear solver buffers"));
                    }
                    mutation.copy_field(&plan.linear_offset, &plan.p_values_offset)?;
                }
                "qp_retained_overlap" => {
                    let retained = plan.retained.as_ref().ok_or_else(|| {
                        unsupported(kind, "an autodiff QP with retained coefficients")
                    })?;
                    if retained.linear_len.to_native() == 0 || plan.linear_len.to_native() == 0 {
                        return Err(unsupported(
                            kind,
                            "nonempty retained and live linear buffers",
                        ));
                    }
                    mutation.copy_field(&retained.linear_offset, &plan.linear_offset)?;
                }
                "qp_state" => mutation.field(&qp.state_region.byte_len, &1u32.to_le_bytes())?,
                "qp_output_overlap" => mutation
                    .copy_field(&qp.output_region.byte_offset, &qp.state_region.byte_offset)?,
                _ => return Err(unknown_kind(kind)),
            }
            Rejection::Semantics(ArtifactValidationKind::QpPlan)
        }
        "autodiff_qp_missing" | "autodiff_qp_plan_count" | "autodiff_qp_duplicate" => {
            mutation.rewrite_autodiff_metadata(artifact, kind)?;
            Rejection::Semantics(ArtifactValidationKind::AutodiffLayout)
        }
        kind if kind.starts_with("autodiff_") => {
            let layout = artifact
                .autodiff_layout()
                .ok_or_else(|| unsupported(kind, "the autodiff profile"))?;
            match kind {
                "autodiff_primal" => {
                    mutation.field(&layout.primal.byte_offset, &4u32.to_le_bytes())?
                }
                "autodiff_primal_length" | "autodiff_tangent" => {
                    let length = if kind == "autodiff_primal_length" {
                        &layout.primal.byte_len
                    } else {
                        &layout.tangent.byte_len
                    };
                    mutation.field(length, &length.to_native().wrapping_add(4).to_le_bytes())?;
                }
                "autodiff_tape" => {
                    let length = layout.reverse_tape.byte_len.to_native();
                    if length < 4 {
                        return Err(unsupported(kind, "a nonempty reverse tape"));
                    }
                    mutation.field(&layout.reverse_tape.byte_len, &(length - 4).to_le_bytes())?;
                }
                "autodiff_tape_offset" => mutation.field(
                    &layout.reverse_tape.byte_offset,
                    &layout
                        .reverse_tape
                        .byte_offset
                        .to_native()
                        .wrapping_add(u32::from(layout.alignment.to_native()))
                        .to_le_bytes(),
                )?,
                "autodiff_alignment" => mutation.field(&layout.alignment, &0u16.to_le_bytes())?,
                "autodiff_region_alignment" => {
                    mutation.field(&layout.tangent.alignment, &0u16.to_le_bytes())?
                }
                "autodiff_bounds" => {
                    if layout.tangent.byte_len.to_native() == 0 {
                        return Err(unsupported(kind, "a nonempty tangent frame"));
                    }
                    mutation.copy_field(&layout.tangent.byte_offset, &layout.byte_len)?;
                }
                "autodiff_overlap" => {
                    if layout.primal.byte_len.to_native() == 0
                        || layout.tangent.byte_len.to_native() == 0
                    {
                        return Err(unsupported(kind, "nonempty primal and tangent frames"));
                    }
                    mutation.copy_field(&layout.tangent.byte_offset, &layout.primal.byte_offset)?;
                }
                "autodiff_qp_index" => {
                    let qp = artifact
                        .inspection()
                        .qps()
                        .next()
                        .ok_or_else(|| unsupported(kind, "an autodiff QP layer"))?
                        .layer;
                    let index = qp
                        .derivative_plan_index
                        .as_ref()
                        .ok_or_else(|| unsupported(kind, "a QP derivative plan index"))?;
                    mutation.field(index, &index.to_native().wrapping_add(1).to_le_bytes())?;
                }
                _ => {
                    let qp = layout
                        .qp
                        .as_ref()
                        .ok_or_else(|| unsupported(kind, "QP derivative metadata"))?;
                    let scratch = &qp.scratch;
                    match kind {
                        "autodiff_qp_scratch" => {
                            if scratch.rhs.byte_len.to_native() == 0 {
                                return Err(unsupported(kind, "a nonempty QP derivative RHS"));
                            }
                            mutation.field(&scratch.rhs.byte_len, &0u32.to_le_bytes())?;
                        }
                        "autodiff_qp_overlap" => {
                            if scratch.rhs.byte_len.to_native() == 0
                                || scratch.kkt_matrix.byte_len.to_native() == 0
                            {
                                return Err(unsupported(kind, "nonempty QP RHS and KKT scratch"));
                            }
                            mutation.copy_field(
                                &scratch.rhs.byte_offset,
                                &scratch.kkt_matrix.byte_offset,
                            )?;
                        }
                        "autodiff_qp_bounds" => {
                            mutation.copy_field(&scratch.rhs.byte_offset, &layout.byte_len)?;
                            mutation.field(&scratch.rhs.byte_len, &4u32.to_le_bytes())?;
                        }
                        "autodiff_qp_overflow" => {
                            let alignment = u32::from(layout.alignment.to_native());
                            let offset = u32::MAX - alignment + 1;
                            mutation.field(&scratch.rhs.byte_offset, &offset.to_le_bytes())?;
                            mutation
                                .field(&scratch.rhs.byte_len, &alignment.max(4).to_le_bytes())?;
                        }
                        _ => {
                            let plan = qp
                                .plans
                                .first()
                                .ok_or_else(|| unsupported(kind, "a QP derivative plan"))?;
                            match kind {
                                "autodiff_qp_executable" | "autodiff_qp_identity" => {
                                    let id = if kind == "autodiff_qp_executable" {
                                        &plan.executable_id
                                    } else {
                                        &plan.layer_index
                                    };
                                    mutation
                                        .field(id, &id.to_native().wrapping_add(1).to_le_bytes())?;
                                }
                                "autodiff_qp_active_tolerance" => mutation
                                    .field(&plan.active_tolerance, &f32::NAN.to_le_bytes())?,
                                "autodiff_qp_pivot_tolerance" => {
                                    mutation.field(&plan.pivot_tolerance, &0f32.to_le_bytes())?
                                }
                                _ => return Err(unknown_kind(kind)),
                            }
                        }
                    }
                }
            }
            Rejection::Semantics(ArtifactValidationKind::AutodiffLayout)
        }
        _ => return Err(unknown_kind(kind)),
    };

    // The public validator guards against schema changes making a requested
    // mutation valid or rejecting it at the wrong validation stage.
    match ValidatedArtifact::validate(&mutation.bytes) {
        Err(error) if rejection.matches(&error) => Ok(PyBytes::new(py, &mutation.bytes)),
        Err(error) => Err(PyRuntimeError::new_err(format!(
            "mutation {kind:?} was rejected in the wrong class: {error}",
        ))),
        Ok(_) => Err(PyRuntimeError::new_err(format!(
            "mutation {kind:?} unexpectedly produced a valid artifact",
        ))),
    }
}

pub(crate) fn register(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_function(wrap_pyfunction!(_test_invalid_artifact, module)?)
}
