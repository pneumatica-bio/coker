use crate::*;
#[cfg(feature = "std")]
use core::mem::align_of;

/// Machine-readable stage of a rejected artifact's semantic validation.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArtifactValidationKind {
    Ordinary,
    QpPlan,
    AutodiffLayout,
}

/// Safe loading failures. Display text is explanatory, never the classification API.
#[derive(Debug, Error)]
pub enum ArtifactLoadError {
    #[error("artifact header needs {expected} bytes, found {actual}")]
    TruncatedHeader { expected: usize, actual: usize },
    #[error("unsupported artifact magic {found:?}")]
    UnsupportedFormat { found: [u8; 8] },
    #[error("unsupported {profile:?} schema: expected {expected}, found {found}")]
    UnsupportedVersion {
        profile: BytecodeProfile,
        expected: u16,
        found: u16,
    },
    #[error("invalid {profile:?} artifact header: {source}")]
    Header {
        profile: BytecodeProfile,
        source: BytecodeHeaderError,
    },
    #[error("invalid {profile:?} archive structure: {detail}")]
    ArchiveStructure {
        profile: BytecodeProfile,
        detail: String,
    },
    #[error("invalid artifact semantics ({kind:?}, executable {executable_id:?}, layer {layer_index:?}): {source}")]
    Semantics {
        kind: ArtifactValidationKind,
        executable_id: Option<u16>,
        layer_index: Option<usize>,
        source: BytecodeError,
    },
    #[error("invalid QP execution capacity: {source}")]
    QpExecutionCapacity { source: QpExecutionCapacityError },
    #[error("encoded QP execution capacity {encoded} differs from graph count {computed}")]
    QpExecutionCapacityMismatch { encoded: u32, computed: u32 },
    #[cfg(feature = "std")]
    #[error("artifact I/O failed: {0}")]
    Io(#[from] std::io::Error),
}

/// Immutable borrowed archive whose complete structure and semantics are validated.
///
/// General safe loading requires `std` (host validation may allocate). Without
/// `std`, only the explicitly unsafe trusted-prevalidated constructor is available.
/// A Rust shared slice must remain immutable; a externally mutable file mapping
/// cannot satisfy that requirement merely because it was mapped read-only.
#[derive(Clone, Copy)]
pub struct ValidatedArtifact<'a> {
    bytes: &'a [u8],
    archive: ValidatedArchive<'a>,
    qp_execution_capacity: usize,
}

#[derive(Clone, Copy)]
enum ValidatedArchive<'a> {
    Standard(&'a ArchivedBytecodeModule),
    Autodiff(&'a ArchivedAutodiffBytecodeModule),
}

/// Checks serialized header, alignment and archive structure only. This does not
/// admit arbitrary bytes as a validated artifact: owned finalizers must first
/// encode their privately owned source with the fully validating public encoder.
#[cfg(feature = "std")]
pub(crate) fn validate_encoded_structure(bytes: &[u8]) -> Result<(), ArtifactLoadError> {
    access_structure(bytes).map(|_| ())
}

#[cfg(feature = "std")]
fn access_structure(bytes: &[u8]) -> Result<ValidatedArchive<'_>, ArtifactLoadError> {
    use rkyv::{access, rancor::Error as RkyvError};
    if bytes.len() < HEADER_SIZE {
        return Err(ArtifactLoadError::TruncatedHeader {
            expected: HEADER_SIZE,
            actual: bytes.len(),
        });
    }
    let found: [u8; 8] = bytes[..8].try_into().expect("checked header length");
    let (profile, version, alignment) = if found == BYTECODE_MAGIC {
        (
            BytecodeProfile::Standard,
            BYTECODE_VERSION,
            align_of::<ArchivedBytecodeModule>(),
        )
    } else if found == AUTODIFF_BYTECODE_MAGIC {
        (
            BytecodeProfile::Autodiff,
            AUTODIFF_BYTECODE_VERSION,
            align_of::<ArchivedAutodiffBytecodeModule>(),
        )
    } else {
        return Err(ArtifactLoadError::UnsupportedFormat { found });
    };
    let found_version = u16::from_le_bytes([bytes[8], bytes[9]]);
    if found_version != version {
        return Err(ArtifactLoadError::UnsupportedVersion {
            profile,
            expected: version,
            found: found_version,
        });
    }
    let start = crate::codec::validate_encoded_header(bytes, &found, version, alignment)
        .map_err(|source| ArtifactLoadError::Header { profile, source })?;
    let payload = &bytes[start..];
    let structure_error = |error: RkyvError| ArtifactLoadError::ArchiveStructure {
        profile,
        detail: error.to_string(),
    };
    match profile {
        BytecodeProfile::Standard => access::<ArchivedBytecodeModule, RkyvError>(payload)
            .map(ValidatedArchive::Standard)
            .map_err(structure_error),
        BytecodeProfile::Autodiff => access::<ArchivedAutodiffBytecodeModule, RkyvError>(payload)
            .map(ValidatedArchive::Autodiff)
            .map_err(structure_error),
    }
}

impl<'a> ValidatedArtifact<'a> {
    /// Validates schema/header, archive alignment/structure, all ordinary and QP
    /// semantics, and the complete derivative layout before returning a view.
    #[cfg(feature = "std")]
    pub fn validate(bytes: &'a [u8]) -> Result<Self, ArtifactLoadError> {
        let archive = access_structure(bytes)?;
        let computed = match archive {
            ValidatedArchive::Standard(module) => {
                let owned =
                    crate::archived::validate_complete_module(module, BytecodeProfile::Standard)?;
                required_qp_execution_capacity(&owned)
                    .map_err(|source| ArtifactLoadError::QpExecutionCapacity { source })?
            }
            ValidatedArchive::Autodiff(module) => {
                let owned = crate::archived::validate_complete_module(
                    &module.module,
                    BytecodeProfile::Autodiff,
                )?;
                let count = required_qp_execution_capacity(&owned)
                    .map_err(|source| ArtifactLoadError::QpExecutionCapacity { source })?;
                crate::archived::validate_archived_autodiff_layout(module, &owned).map_err(
                    |source| ArtifactLoadError::Semantics {
                        kind: ArtifactValidationKind::AutodiffLayout,
                        executable_id: None,
                        layer_index: None,
                        source,
                    },
                )?;
                count
            }
        };
        let encoded = u32::from_le_bytes(bytes[12..16].try_into().expect("checked header length"));
        if encoded != computed {
            return Err(ArtifactLoadError::QpExecutionCapacityMismatch { encoded, computed });
        }
        Ok(Self {
            bytes,
            archive,
            qp_execution_capacity: computed as usize,
        })
    }

    /// Borrows generated or otherwise trusted-prevalidated immutable bytes.
    ///
    /// # Safety
    /// The entire archive must satisfy this version's header/schema, rkyv
    /// alignment/structure, ordinary/QP semantics, complete autodiff layout and
    /// exact graph-validated QP execution capacity in header bytes 12..16.
    /// Storage must remain immutable, aligned and alive for `'a`; compiler
    /// provenance or a previous validation of different bytes is insufficient.
    pub unsafe fn from_trusted_bytes(bytes: &'a [u8]) -> Self {
        let archive = if bytes[..8] == AUTODIFF_BYTECODE_MAGIC {
            // SAFETY: guaranteed by caller for the full archive and lifetime.
            ValidatedArchive::Autodiff(unsafe { bind_autodiff_module(bytes) })
        } else {
            // SAFETY: guaranteed by caller for the full archive and lifetime.
            ValidatedArchive::Standard(unsafe { bind_module(bytes) })
        };
        let qp_execution_capacity =
            u32::from_le_bytes(bytes[12..16].try_into().expect("trusted complete header")) as usize;
        Self {
            bytes,
            archive,
            qp_execution_capacity,
        }
    }

    pub fn as_bytes(self) -> &'a [u8] {
        self.bytes
    }
    /// Exact entry-call QP diagnostic capacity, checked once at host admission.
    /// This getter performs no allocation, graph traversal, or validation.
    pub fn qp_execution_capacity(self) -> usize {
        self.qp_execution_capacity
    }
    /// Encoded payload alignment in bytes, already checked against the archive
    /// type at admission. This is distinct from execution workspace alignment.
    pub fn archive_alignment(self) -> usize {
        u16::from_le_bytes([self.bytes[10], self.bytes[11]]) as usize
    }
    /// The compact13 and AD4 schemas have exactly one public entry, executable 0.
    pub fn entry_point(self) -> u16 {
        0
    }
    pub fn profile(self) -> BytecodeProfile {
        match self.archive {
            ValidatedArchive::Standard(_) => BytecodeProfile::Standard,
            ValidatedArchive::Autodiff(_) => BytecodeProfile::Autodiff,
        }
    }
    pub fn module(self) -> &'a ArchivedBytecodeModule {
        match self.archive {
            ValidatedArchive::Standard(module) => module,
            ValidatedArchive::Autodiff(module) => &module.module,
        }
    }
    pub fn autodiff_layout(self) -> Option<&'a ArchivedAutodiffLayout> {
        match self.archive {
            ValidatedArchive::Standard(_) => None,
            ValidatedArchive::Autodiff(module) => Some(&module.layout),
        }
    }
    #[cfg(feature = "std")]
    pub(crate) fn autodiff_module(self) -> Option<&'a ArchivedAutodiffBytecodeModule> {
        match self.archive {
            ValidatedArchive::Standard(_) => None,
            ValidatedArchive::Autodiff(module) => Some(module),
        }
    }
    pub fn workspace_requirements(self) -> WorkspaceRequirements {
        match self.autodiff_layout() {
            Some(layout) => WorkspaceRequirements {
                byte_len: layout.byte_len.to_native(),
                alignment: layout.alignment.to_native(),
            },
            None => WorkspaceRequirements {
                byte_len: self.module().workspace.byte_len.to_native(),
                alignment: self.module().workspace.alignment.to_native(),
            },
        }
    }
    /// One allocation-free implementation for compiler-owned and external artifacts.
    pub fn inspection(self) -> ArtifactInspection<'a> {
        ArtifactInspection { artifact: self }
    }
}

/// Ordered flattened public buffer segment; internal workspace offsets are opaque.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct IoInspection {
    pub index: usize,
    pub flat_offset: usize,
    pub length: usize,
    /// The current schema retains no public IO names.
    pub name: Option<&'static str>,
}

/// Capabilities required by this artifact, not claims about a particular runtime build.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RuntimeCapabilities {
    pub ordinary: bool,
    pub internal_calls: bool,
    pub embedded_qp_ldl: bool,
    pub autodiff: bool,
    pub qp_autodiff: bool,
}

/// QP identity is its physical executable/layer pair, not traversal order.
#[derive(Clone, Copy)]
pub struct QpInspection<'a> {
    pub executable_id: u16,
    pub layer_index: usize,
    pub layer: &'a ArchivedQpLayer,
}

impl QpInspection<'_> {
    pub fn abi_version(self) -> u16 {
        self.layer.solver_plan.abi_version.to_native()
    }
    pub fn plan_version(self) -> u16 {
        self.layer.solver_plan.version.to_native()
    }
    pub fn profile(self) -> EmbeddedQpProfile {
        match self.layer.solver_plan.profile {
            ArchivedEmbeddedQpProfile::QpV4EmbeddedLdl => EmbeddedQpProfile::QpV4EmbeddedLdl,
        }
    }
    /// All nine actual embedded fields, not reconstructed defaults.
    pub fn settings(self) -> EmbeddedQpSettings {
        let value = &self.layer.parameters;
        EmbeddedQpSettings {
            termination_tolerance: value.termination_tolerance.to_native(),
            max_iterations: value.max_iterations.to_native(),
            pmm_enabled: value.pmm_enabled,
            pmm_delta: value.pmm_delta.to_native(),
            pmm_rho: value.pmm_rho.to_native(),
            pmm_delta_min: value.pmm_delta_min.to_native(),
            pmm_rho_min: value.pmm_rho_min.to_native(),
            ldl_pivot_tolerance: value.ldl_pivot_tolerance.to_native(),
            warm_start: value.warm_start,
        }
    }
}

/// Shared borrowed inspection facade; all iteration directly borrows archive storage.
#[derive(Clone, Copy)]
pub struct ArtifactInspection<'a> {
    artifact: ValidatedArtifact<'a>,
}

impl<'a> ArtifactInspection<'a> {
    pub fn format_magic(self) -> [u8; 8] {
        match self.profile() {
            BytecodeProfile::Standard => BYTECODE_MAGIC,
            BytecodeProfile::Autodiff => AUTODIFF_BYTECODE_MAGIC,
        }
    }
    pub fn format_version(self) -> u16 {
        match self.profile() {
            BytecodeProfile::Standard => BYTECODE_VERSION,
            BytecodeProfile::Autodiff => AUTODIFF_BYTECODE_VERSION,
        }
    }
    pub fn profile(self) -> BytecodeProfile {
        self.artifact.profile()
    }
    pub fn workspace_requirements(self) -> WorkspaceRequirements {
        self.artifact.workspace_requirements()
    }
    pub fn archive_alignment(self) -> usize {
        self.artifact.archive_alignment()
    }
    pub fn entry_point(self) -> u16 {
        self.artifact.entry_point()
    }
    pub fn qp_execution_capacity(self) -> usize {
        self.artifact.qp_execution_capacity()
    }
    pub fn inputs(self) -> impl Iterator<Item = IoInspection> + 'a {
        self.artifact
            .module()
            .entry_program()
            .expect("validated entry")
            .input_specs
            .iter()
            .enumerate()
            .scan(0usize, |offset, (index, spec)| {
                let length = spec.length.to_native() as usize;
                let info = IoInspection {
                    index,
                    flat_offset: *offset,
                    length,
                    name: None,
                };
                *offset += length;
                Some(info)
            })
    }
    pub fn outputs(self) -> impl Iterator<Item = IoInspection> + 'a {
        self.artifact
            .module()
            .entry_program()
            .expect("validated entry")
            .output_specs
            .iter()
            .enumerate()
            .scan(0usize, |offset, (index, spec)| {
                let length = spec.length.to_native() as usize;
                let info = IoInspection {
                    index,
                    flat_offset: *offset,
                    length,
                    name: None,
                };
                *offset += length;
                Some(info)
            })
    }
    pub fn input_length(self) -> usize {
        self.inputs().map(|spec| spec.length).sum()
    }
    pub fn output_length(self) -> usize {
        self.outputs().map(|spec| spec.length).sum()
    }
    pub fn qps(self) -> impl Iterator<Item = QpInspection<'a>> + 'a {
        self.artifact
            .module()
            .executables
            .iter()
            .enumerate()
            .flat_map(|(id, executable)| {
                let ArchivedExecutable::Program(program) = executable;
                program.intermediate_layers.iter().enumerate().filter_map(
                    move |(layer_index, layer)| match layer {
                        ArchivedLayer::Qp(layer) => Some(QpInspection {
                            executable_id: id as u16,
                            layer_index,
                            layer,
                        }),
                        _ => None,
                    },
                )
            })
    }
    pub fn capabilities(self) -> RuntimeCapabilities {
        let qp = self.qps().next().is_some();
        let calls = self.artifact.module().executables.iter().any(|executable| {
            let ArchivedExecutable::Program(program) = executable;
            program
                .intermediate_layers
                .iter()
                .any(|layer| matches!(layer, ArchivedLayer::Evaluate(_)))
        });
        RuntimeCapabilities {
            ordinary: true,
            internal_calls: calls,
            embedded_qp_ldl: qp,
            autodiff: self.profile() == BytecodeProfile::Autodiff,
            qp_autodiff: qp && self.profile() == BytecodeProfile::Autodiff,
        }
    }
    /// Instances retain independent QP state; explicit reset restores cold state.
    pub fn persistent_qp_state(self) -> bool {
        self.qps().next().is_some()
    }
}
