use super::*;
use core::mem::align_of;
use rkyv::util::AlignedVec;
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};

mod qp;

thread_local! {
    static TRACK_ALLOCATIONS: Cell<bool> = const { Cell::new(false) };
    static ALLOCATION_COUNT: Cell<usize> = const { Cell::new(0) };
}

struct CountingAllocator;

#[global_allocator]
static GLOBAL_ALLOCATOR: CountingAllocator = CountingAllocator;

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_allocation();
        System.alloc(layout)
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        System.dealloc(ptr, layout)
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_allocation();
        System.realloc(ptr, layout, new_size)
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_allocation();
        System.alloc_zeroed(layout)
    }
}

fn record_allocation() {
    if TRACK_ALLOCATIONS.with(Cell::get) {
        ALLOCATION_COUNT.with(|count| count.set(count.get() + 1));
    }
}

pub(crate) struct AllocationTracker;

impl AllocationTracker {
    pub(crate) fn start() -> Self {
        TRACK_ALLOCATIONS.with(|flag| flag.set(true));
        ALLOCATION_COUNT.with(|count| count.set(0));
        Self
    }

    pub(crate) fn count() -> usize {
        ALLOCATION_COUNT.with(Cell::get)
    }
}

impl Drop for AllocationTracker {
    fn drop(&mut self) {
        TRACK_ALLOCATIONS.with(|flag| flag.set(false));
    }
}

fn workspace() -> WorkspaceRequirements {
    WorkspaceRequirements {
        byte_len: 1024,
        alignment: 16,
    }
}

fn single_function_module() -> BytecodeModule {
    BytecodeModule::new(workspace(), vec![Program::new(0, vec![], vec![], vec![])])
}

fn program(
    slots: u32,
    inputs: &[(u32, u16)],
    outputs: &[(u32, u16)],
    layers: Vec<Layer>,
) -> Program {
    Program::new(
        slots,
        inputs
            .iter()
            .map(|&(workspace_offset, length)| InputSpec {
                workspace_offset,
                length,
            })
            .collect(),
        outputs
            .iter()
            .map(|&(workspace_offset, length)| OutputSpec {
                workspace_offset,
                length,
            })
            .collect(),
        layers,
    )
}

fn aligned(bytes: &[u8]) -> AlignedVec<16> {
    let mut aligned = AlignedVec::with_capacity(bytes.len());
    aligned.extend_from_slice(bytes);
    aligned
}

fn assert_borrowed<T>(bytes: &[u8], value: *const T) {
    let payload = bytes[payload_start_offset(ARCHIVED_MODULE_ALIGNMENT)..].as_ptr() as usize;
    assert!((payload..bytes.as_ptr() as usize + bytes.len()).contains(&(value as usize)));
}

fn assert_semantics(
    result: Result<ValidatedArtifact<'_>, ArtifactLoadError>,
    kind: ArtifactValidationKind,
    location: Option<(Option<u16>, Option<usize>)>,
    case: &str,
) {
    assert!(
        matches!(result, Err(ArtifactLoadError::Semantics {
        kind: actual, executable_id, layer_index, ..
    }) if actual == kind && location.is_none_or(|expected| (executable_id, layer_index) == expected)),
        "accepted or misclassified {case}"
    );
}

fn assert_owned_semantics(
    result: Result<(), BytecodeError>,
    kind: ArtifactValidationKind,
    location: Option<(Option<u16>, Option<usize>)>,
    case: &str,
) {
    match result {
        Err(BytecodeError::Load(error)) => assert_semantics(Err(*error), kind, location, case),
        _ => panic!("accepted or misclassified owned {case}"),
    }
}

fn qp_layer_mut(module: &mut BytecodeModule) -> &mut QpLayer {
    let Executable::Program(program) = &mut module.executables[0];
    let Layer::Qp(layer) = &mut program.intermediate_layers[0] else {
        panic!("expected QP fixture")
    };
    layer
}

fn autodiff_layout() -> AutodiffLayout {
    let reverse_tape_bytes = required_reverse_tape_bytes(&single_function_module()).unwrap();
    AutodiffLayout {
        primal: AutodiffMemoryRegion {
            byte_offset: 0,
            byte_len: 1024,
            alignment: 16,
        },
        reverse_tape: AutodiffMemoryRegion {
            byte_offset: 1024,
            byte_len: reverse_tape_bytes,
            alignment: 16,
        },
        tangent: AutodiffMemoryRegion {
            byte_offset: 1024 + reverse_tape_bytes,
            byte_len: 1024,
            alignment: 16,
        },
        qp: None,
        byte_len: 2048 + reverse_tape_bytes,
        alignment: 16,
    }
}

#[test]
fn autodiff_encoding_rejects_invalid_evaluation_bytecode() {
    let module = BytecodeModule::new(workspace(), vec![]);
    assert!(module.validate_semantics().is_err());
    let wrapped = AutodiffBytecodeModule {
        module,
        layout: autodiff_layout(),
    };

    assert!(matches!(
        encode_autodiff_module(&wrapped),
        Err(BytecodeError::Load(_))
    ));
}

#[test]
fn autodiff_layout_requires_reachable_residual_tape() {
    let residual = Program::new(
        2,
        vec![],
        vec![],
        vec![Layer::ResidualBilinear(ResidualBilinearLayer {
            inout_offset: 0,
            inout_length: 2,
            terms: BilinearTerms {
                row_offsets: vec![0, 0, 0],
                left: vec![],
                right: vec![],
                coefficient: vec![],
            },
        })],
    );
    let module = BytecodeModule::new(workspace(), vec![residual]);

    let mut layout = autodiff_layout();
    layout.reverse_tape.byte_len = required_reverse_tape_bytes(&module).unwrap();
    layout.tangent.byte_offset = 1024 + layout.reverse_tape.byte_len;
    layout.byte_len = layout.tangent.byte_offset + 1024;
    let wrapped = AutodiffBytecodeModule { module, layout };
    let encoded = encode_autodiff_module(&wrapped).unwrap();
    let aligned = aligned(&encoded);
    assert!(unsafe { bind_autodiff_module(&aligned) }
        .layout
        .qp
        .is_none());

    let mut invalid = wrapped;
    invalid.layout.reverse_tape.byte_len = 0;
    assert!(matches!(
        encode_autodiff_module(&invalid),
        Err(BytecodeError::Encode(_))
    ));
}

#[test]
fn encode_archives_pad_payloads_to_declared_alignment() {
    let module = single_function_module();
    let module_encoded = encode_module(&module).unwrap();
    let module_alignment = u16::from_le_bytes(
        module_encoded[MAGIC.len() + 2..MAGIC.len() + 4]
            .try_into()
            .expect("module header stores alignment bytes"),
    ) as usize;
    let module_payload_offset = payload_start_offset(module_alignment);
    assert_eq!(
        &module_encoded[MAGIC.len() + 2..MAGIC.len() + 4],
        &(ARCHIVED_MODULE_ALIGNMENT as u16).to_le_bytes()
    );
    assert_eq!(module_payload_offset % module_alignment, 0);
    assert!(module_encoded[HEADER_SIZE..module_payload_offset]
        .iter()
        .all(|byte| *byte == 0));
    let aligned = aligned(&module_encoded);
    assert!(unsafe { bind_module(aligned.as_slice()) }
        .entry_program()
        .is_some());
}

#[test]
fn archived_program_views_borrow_from_mapped_bytes() {
    let entry_program = Program::new(0, vec![], vec![], vec![]);
    let generic_program = program(
        12,
        &[(1, 2)],
        &[(4, 1)],
        vec![Layer::Generic(GenericLayer {
            in_offset: 1,
            out_offset: 4,
            in_length: 2,
            out_length: 1,
            ops: vec![RowOp {
                first: 0,
                second: 1,
                op: NonlinearOp::Div,
            }],
            literals: vec![],
        })],
    );
    let module = BytecodeModule::new(workspace(), vec![entry_program, generic_program]);
    let encoded = encode_module(&module).unwrap();
    let aligned = aligned(&encoded);

    let _tracker = AllocationTracker::start();
    let archived = unsafe { bind_module(aligned.as_slice()) };
    assert_borrowed(&aligned, archived as *const ArchivedBytecodeModule);
    let entry = archived.entry_program().unwrap();
    let program = archived.program(1).unwrap();

    assert_eq!(AllocationTracker::count(), 0);
    assert!(core::ptr::eq(archived.program(0).unwrap(), entry));
    assert_eq!(entry.local_scalar_slots(), 0);
    assert_eq!(entry.intermediate_layers().len(), 0);

    assert_eq!(program.local_scalar_slots(), 12);
    assert_eq!(program.input_specs().len(), 1);
    assert_eq!(program.output_specs().len(), 1);
    assert_eq!(program.intermediate_layers().len(), 1);

    assert_borrowed(&aligned, program as *const ArchivedProgram);
    assert_borrowed(&aligned, program.input_specs().as_ptr());
    assert_borrowed(&aligned, program.intermediate_layers().as_ptr());

    match &program.intermediate_layers()[0] {
        ArchivedLayer::Generic(generic_layer) => {
            assert_eq!(generic_layer.in_offset.to_native(), 1);
            assert_eq!(generic_layer.out_offset.to_native(), 4);
            assert_eq!(generic_layer.in_length.to_native(), 2);
            assert_eq!(generic_layer.out_length.to_native(), 1);
            assert_eq!(generic_layer.ops.len(), 1);
            let row_operation = &generic_layer.ops[0];
            assert_eq!(row_operation.first.to_native(), 0);
            assert_eq!(row_operation.second.to_native(), 1);
            assert!(matches!(row_operation.op, ArchivedNonlinearOp::Div));
        }
        _ => panic!("expected generic layer"),
    }

    assert_eq!(AllocationTracker::count(), 0);
}

/// Serializes malformed semantic records without going through the safe encoder.
fn unchecked_test_archive<T>(module: &T, profile: BytecodeProfile) -> AlignedVec<16>
where
    T: for<'a> rkyv::Serialize<
        rkyv::api::high::HighSerializer<
            AlignedVec,
            rkyv::ser::allocator::ArenaHandle<'a>,
            rkyv::rancor::Error,
        >,
    >,
{
    let payload = rkyv::to_bytes::<rkyv::rancor::Error>(module).unwrap();
    let (magic, version, alignment) = match profile {
        BytecodeProfile::Standard => (
            BYTECODE_MAGIC,
            BYTECODE_VERSION,
            align_of::<ArchivedBytecodeModule>(),
        ),
        BytecodeProfile::Autodiff => (
            AUTODIFF_BYTECODE_MAGIC,
            AUTODIFF_BYTECODE_VERSION,
            align_of::<ArchivedAutodiffBytecodeModule>(),
        ),
    };
    let mut bytes = Vec::new();
    BytecodeHeader {
        payload_alignment: alignment as u16,
        qp_execution_capacity: 0,
    }
    .write_into(&mut bytes, &magic, version);
    bytes.resize(payload_start_offset(alignment), 0);
    bytes.extend_from_slice(&payload);
    aligned(&bytes)
}

#[test]
fn external_loading_snapshots_bytes_and_validation_transfers_storage() {
    let compiled = CompiledArtifact::finalize(single_function_module()).unwrap();
    let mut source = compiled.to_bytes();
    let loaded = crate::LoadedArtifact::from_bytes(&source);
    let pointer = loaded.as_bytes().as_ptr();
    source.fill(0);
    assert_eq!(loaded.as_bytes(), compiled.as_bytes());
    let validated = loaded.validate().unwrap();
    assert_eq!(validated.as_bytes().as_ptr(), pointer);
    assert_eq!(validated.as_bytes(), compiled.as_bytes());
    let malformed = crate::LoadedArtifact::from_bytes(b"not bytecode");
    assert_eq!(malformed.as_bytes(), b"not bytecode");
    assert!(malformed.validate().is_err());
}

#[test]
fn file_loading_does_not_validate_and_retains_its_private_snapshot() {
    let path = std::env::temp_dir().join(format!(
        "coker-artifact-snapshot-{}.bin",
        std::process::id()
    ));
    let compiled = CompiledArtifact::finalize(single_function_module()).unwrap();
    std::fs::write(&path, compiled.as_bytes()).unwrap();
    let loaded = crate::LoadedArtifact::load_path(&path).unwrap();
    std::fs::write(&path, b"not bytecode").unwrap();
    let malformed = crate::LoadedArtifact::load_path(&path).unwrap();
    std::fs::remove_file(&path).unwrap();
    assert_eq!(loaded.as_bytes(), compiled.as_bytes());
    assert!(loaded.validate().is_ok());
    assert_eq!(malformed.as_bytes(), b"not bytecode");
    assert!(malformed.validate().is_err());
}

#[test]
fn explicit_validation_rejects_headers_truncation_and_wrong_schema() {
    let valid = CompiledArtifact::finalize(single_function_module()).unwrap();
    for length in 0..valid.as_bytes().len() {
        assert!(
            crate::LoadedArtifact::from_bytes(&valid.as_bytes()[..length])
                .validate()
                .is_err(),
            "accepted truncated length {length}"
        );
    }
    let mut bytes = valid.to_bytes();
    bytes[0] ^= 1;
    assert!(matches!(
        crate::LoadedArtifact::from_bytes(&bytes).validate(),
        Err(ArtifactLoadError::UnsupportedFormat { .. })
    ));
    bytes = valid.to_bytes();
    bytes[8..10].copy_from_slice(&(BYTECODE_VERSION + 1).to_le_bytes());
    assert!(matches!(
        crate::LoadedArtifact::from_bytes(&bytes).validate(),
        Err(ArtifactLoadError::UnsupportedVersion {
            profile: BytecodeProfile::Standard,
            ..
        })
    ));
    bytes = valid.to_bytes();
    bytes[10..12].copy_from_slice(&3u16.to_le_bytes());
    assert!(matches!(
        crate::LoadedArtifact::from_bytes(&bytes).validate(),
        Err(ArtifactLoadError::Header {
            source: BytecodeHeaderError::InvalidPayloadAlignment { actual: 3 },
            ..
        })
    ));
    let mut wrong = unchecked_test_archive(
        &AutodiffBytecodeModule {
            module: single_function_module(),
            layout: autodiff_layout(),
        },
        BytecodeProfile::Autodiff,
    );
    wrong[..8].copy_from_slice(&BYTECODE_MAGIC);
    wrong[8..10].copy_from_slice(&BYTECODE_VERSION.to_le_bytes());
    assert!(ValidatedArtifact::validate(&wrong).is_err());
}

#[test]
fn checked_and_trusted_payload_offsets_use_the_encoded_alignment() {
    let payload = rkyv::to_bytes::<rkyv::rancor::Error>(&single_function_module()).unwrap();
    let mut bytes = Vec::new();
    BytecodeHeader {
        payload_alignment: 64,
        qp_execution_capacity: 0,
    }
    .write_into(&mut bytes, &BYTECODE_MAGIC, BYTECODE_VERSION);
    bytes.resize(64, 0);
    bytes.extend_from_slice(&payload);
    let owned = crate::LoadedArtifact::from_bytes(&bytes)
        .validate()
        .unwrap();
    let checked = ValidatedArtifact::validate(owned.as_bytes()).unwrap();
    let trusted = owned.validated();
    assert_eq!(checked.inspection().archive_alignment(), 64);
    assert_eq!(trusted.inspection().archive_alignment(), 64);
    assert_eq!(checked.inspection().entry_point(), 0);
    assert!(core::ptr::eq(checked.module(), trusted.module()));
    assert!(core::ptr::eq(checked.module(), unsafe {
        bind_module(owned.as_bytes())
    }));
}

#[test]
fn safe_loader_rejects_invalid_calls_ranges_and_recursion() {
    type CorruptProgram = fn(&mut Program);
    let cases: &[(&str, CorruptProgram)] = &[
        ("missing callee", |entry| {
            entry
                .intermediate_layers
                .push(Layer::Evaluate(EvaluateLayer {
                    callee_function_id: 7,
                    input_bindings: vec![],
                    output_bindings: vec![],
                }));
        }),
        ("recursive call", |entry| {
            entry
                .intermediate_layers
                .push(Layer::Evaluate(EvaluateLayer {
                    callee_function_id: 0,
                    input_bindings: vec![],
                    output_bindings: vec![],
                }));
        }),
        ("input range", |entry| {
            entry.input_specs.push(InputSpec {
                workspace_offset: u32::MAX,
                length: 2,
            });
        }),
        ("gather source", |entry| {
            entry.intermediate_layers.push(Layer::Gather(GatherLayer {
                source_offsets: vec![4],
                destination_offset: 0,
            }));
        }),
    ];
    for &(case, corrupt) in cases {
        let mut invalid = single_function_module();
        let Executable::Program(entry) = &mut invalid.executables[0];
        corrupt(entry);
        let bytes = unchecked_test_archive(&invalid, BytecodeProfile::Standard);
        assert_semantics(
            ValidatedArtifact::validate(&bytes),
            ArtifactValidationKind::Ordinary,
            None,
            case,
        );
        for result in [
            encode_module(&invalid).map(|_| ()),
            CompiledArtifact::finalize(invalid).map(|_| ()),
        ] {
            assert_owned_semantics(result, ArtifactValidationKind::Ordinary, None, case);
        }
    }
}

#[test]
fn safe_loader_validates_all_ordinary_autodiff_regions() {
    for case in [
        "overlap",
        "primal offset",
        "short primal",
        "missing tape",
        "bounds",
    ] {
        let mut layout = autodiff_layout();
        match case {
            "overlap" => layout.tangent.byte_offset = 512,
            "primal offset" => layout.primal.byte_offset = 16,
            "short primal" => layout.primal.byte_len = 16,
            "missing tape" => layout.reverse_tape.byte_len = 0,
            "bounds" => layout.byte_len = 1024,
            _ => unreachable!(),
        }
        let module = AutodiffBytecodeModule {
            module: single_function_module(),
            layout,
        };
        let bytes = unchecked_test_archive(&module, BytecodeProfile::Autodiff);
        assert_semantics(
            ValidatedArtifact::validate(&bytes),
            ArtifactValidationKind::AutodiffLayout,
            None,
            case,
        );
        for result in [
            encode_autodiff_module(&module).map(|_| ()),
            CompiledArtifact::finalize_autodiff(module.clone()).map(|_| ()),
        ] {
            assert!(
                matches!(result, Err(BytecodeError::Encode(_))),
                "accepted or misclassified owned layout case {case}"
            );
        }
    }
}

#[test]
fn inspection_is_shared_borrowed_and_allocation_free() {
    let module = BytecodeModule::new(
        workspace(),
        vec![program(6, &[(0, 1), (1, 2)], &[(4, 2), (0, 1)], vec![])],
    );
    let owned = CompiledArtifact::finalize(module).unwrap();
    let external = crate::LoadedArtifact::from_bytes(owned.as_bytes())
        .validate()
        .unwrap();
    let borrowed = ValidatedArtifact::validate(external.as_bytes()).unwrap();
    let _tracker = AllocationTracker::start();
    let info = borrowed.inspection();
    assert_eq!(info.format_magic(), BYTECODE_MAGIC);
    assert_eq!(
        info.workspace_requirements(),
        owned.validated().inspection().workspace_requirements()
    );
    assert_eq!(info.input_length(), 3);
    assert_eq!(info.output_length(), 3);
    assert_eq!(
        info.inputs().nth(1).unwrap(),
        IoInspection {
            index: 1,
            flat_offset: 1,
            length: 2,
            name: None
        }
    );
    assert_eq!(info.outputs().nth(1).unwrap().flat_offset, 2);
    assert_eq!(info.qps().count(), 0);
    assert!(!info.capabilities().autodiff);
    assert!(core::ptr::eq(
        borrowed.module(),
        external.validated().module()
    ));
    assert_eq!(AllocationTracker::count(), 0);
}
