use super::*;
use coker_bytecode::{BytecodeModule, InputSpec, OutputSpec, Program, WorkspaceRequirements};
use serde_json::{json, Value};
use std::sync::atomic::{AtomicU64, Ordering};

static STAGE_ID: AtomicU64 = AtomicU64::new(0);

pub(super) struct TemporaryDirectory(pub(super) PathBuf);
impl TemporaryDirectory {
    pub(super) fn new() -> Self {
        loop {
            let id = STAGE_ID.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("coker-deployment-test-{}-{id}", std::process::id()));
            match fs::create_dir(&path) {
                Ok(()) => return Self(path),
                Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
                Err(error) => panic!("temporary directory: {error}"),
            }
        }
    }
}
impl Drop for TemporaryDirectory {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn artifact(length: u16) -> CompiledArtifact {
    let (inputs, outputs) = if length == 0 {
        (vec![], vec![])
    } else {
        (
            vec![InputSpec {
                workspace_offset: 0,
                length,
            }],
            vec![OutputSpec {
                workspace_offset: 0,
                length,
            }],
        )
    };
    CompiledArtifact::finalize(BytecodeModule::new(
        WorkspaceRequirements {
            byte_len: u32::from(length) * 4,
            alignment: 16,
        },
        vec![Program::new(u32::from(length), inputs, outputs, vec![])],
    ))
    .unwrap()
}

// These byte payloads exercise the manifest/hash admission boundary; execution
// and native library linking are covered by actual SDK C/C++ consumer smoke.
fn sdk_fixture(root: &Path) -> Value {
    fs::create_dir(root).unwrap();
    let payloads: [(&str, &[u8]); 11] = [
        ("include/coker_runtime.h", b"header admission payload"),
        ("lib/libcoker_runtime_ffi.a", b"archive admission payload"),
        (
            "lib/libcoker_runtime_core.a",
            b"core archive admission payload",
        ),
        ("include/coker_platform.h", b"selector admission payload"),
        (
            "platform/coker_platform.c",
            b"platform source admission payload",
        ),
        (
            "include/coker_platform_portable.h",
            b"portable platform admission payload",
        ),
        (
            "include/platform/coker_platform_windows.h",
            b"windows platform admission payload",
        ),
        (
            "include/platform/coker_platform_linux.h",
            b"linux platform admission payload",
        ),
        (
            "include/platform/coker_platform_generic.h",
            b"generic platform admission payload",
        ),
        ("LICENSE.txt", b"runtime license admission payload"),
        ("THIRD_PARTY_NOTICES.txt", b"notices admission payload"),
    ];
    let mut hashes = BTreeMap::new();
    for (relative, bytes) in payloads {
        let path = root.join(relative);
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(path, bytes).unwrap();
        hashes.insert(relative, hash_bytes(bytes));
    }
    let value = json!({
        "schema": 2, "abi_version": 1, "runtime_version": env!("CARGO_PKG_VERSION"),
        "target": "x86_64-unknown-linux-gnu", "endian": "little", "float_bits": 32,
        "archive_pointer_bits": 64, "host_pointer_bits": usize::BITS,
        "standard_format_version": coker_bytecode::BYTECODE_VERSION,
        "autodiff_format_version": coker_bytecode::AUTODIFF_BYTECODE_VERSION,
        "features": ["freestanding"], "header": "include/coker_runtime.h",
        "static_library": "lib/libcoker_runtime_ffi.a", "shared_library": null,
        "import_library": null, "link_libraries": [], "payload_sha256": hashes,
        "platform": {
            "abi_version": 1, "core_library": "lib/libcoker_runtime_core.a",
            "selector": "include/coker_platform.h", "source": "platform/coker_platform.c",
            "headers": ["include/coker_platform_portable.h",
                "include/platform/coker_platform_windows.h", "include/platform/coker_platform_linux.h",
                "include/platform/coker_platform_generic.h"],
            "selected_header": "include/platform/coker_platform_linux.h",
            "selection_macro": "COKER_PLATFORM_HEADER"
        },
        "license": "LICENSE.txt", "notices": ["THIRD_PARTY_NOTICES.txt"]
    });
    save_sdk(root, &value);
    value
}

fn save_sdk(root: &Path, value: &Value) {
    fs::write(root.join("sdk.json"), serde_json::to_vec(value).unwrap()).unwrap();
}

#[test]
fn incompatible_sdk_metadata_rejected_before_destination_creation() {
    let temporary = TemporaryDirectory::new();
    let sdk = temporary.0.join("sdk");
    let good = sdk_fixture(&sdk);
    let artifact = artifact(1);
    for (field, replacement) in [
        ("schema", json!(1)),
        ("abi_version", json!(2)),
        ("runtime_version", json!("0.0.0")),
        ("target", json!("")),
        ("endian", json!("big")),
        ("float_bits", json!(64)),
        ("archive_pointer_bits", json!(32)),
        (
            "host_pointer_bits",
            json!(if usize::BITS == 64 { 32 } else { 64 }),
        ),
        ("standard_format_version", json!(0)),
        ("autodiff_format_version", json!(0)),
    ] {
        let mut value = good.clone();
        value[field] = replacement;
        save_sdk(&sdk, &value);
        let destination = temporary.0.join("deployment");
        assert!(matches!(
            export_deployment(&artifact, &sdk, &destination, "controller"),
            Err(DeploymentError::Compatibility(_))
        ));
        assert!(!destination.exists());
    }
}

#[test]
fn std_dependencies_and_incomplete_platforms_cannot_be_exported() {
    let temporary = TemporaryDirectory::new();
    let sdk = temporary.0.join("sdk");
    let good = sdk_fixture(&sdk);
    let artifact = artifact(1);
    let destination = temporary.0.join("deployment");
    for (field, replacement) in [
        ("features", json!(["std"])),
        ("features", json!(["freestanding", "std"])),
        ("link_libraries", json!(["-lm"])),
        ("link_libraries", json!(["/defaultlib:kernel32.lib"])),
        ("platform", json!({})),
    ] {
        let mut value = good.clone();
        value[field] = replacement;
        save_sdk(&sdk, &value);
        assert!(export_deployment(&artifact, &sdk, &destination, "controller").is_err());
        assert!(!destination.exists());
    }
    for (field, replacement) in [
        ("abi_version", json!(2)),
        ("core_library", json!("lib/other.a")),
        ("selection_macro", json!("OTHER_PLATFORM")),
        ("selected_header", json!("include/unpackaged.h")),
        (
            "headers",
            json!(["include/platform/coker_platform_linux.h"]),
        ),
    ] {
        let mut value = good.clone();
        value["platform"][field] = replacement;
        save_sdk(&sdk, &value);
        assert!(export_deployment(&artifact, &sdk, &destination, "controller").is_err());
        assert!(!destination.exists());
    }
    for path in [
        "lib/libcoker_runtime_core.a",
        "platform/coker_platform.c",
        "include/coker_platform.h",
        "include/platform/coker_platform_generic.h",
    ] {
        save_sdk(&sdk, &good);
        let original = fs::read(sdk.join(path)).unwrap();
        fs::write(sdk.join(path), b"tampered platform payload").unwrap();
        assert!(export_deployment(&artifact, &sdk, &destination, "controller").is_err());
        assert!(!destination.exists());
        fs::write(sdk.join(path), original).unwrap();
    }
}

#[test]
fn compatible_new_target_and_packaged_custom_platform_are_exportable() {
    let temporary = TemporaryDirectory::new();
    let sdk = temporary.0.join("sdk");
    let mut value = sdk_fixture(&sdk);
    let custom = "include/platform/customer.h";
    let bytes = b"custom platform header admission payload";
    fs::write(sdk.join(custom), bytes).unwrap();
    value["platform"]["headers"]
        .as_array_mut()
        .unwrap()
        .push(json!(custom));
    value["platform"]["selected_header"] = json!(custom);
    value["payload_sha256"][custom] = json!(hash_bytes(bytes));
    value["target"] = json!("customer-compatible-none");
    save_sdk(&sdk, &value);
    let destination = temporary.0.join("deployment");
    let manifest = export_deployment(&artifact(1), &sdk, &destination, "controller").unwrap();
    assert_eq!(manifest.platform.selected_header, custom);
    assert_eq!(fs::read(destination.join(custom)).unwrap(), bytes);
    assert_eq!(manifest.runtime_payload_sha256[custom], hash_bytes(bytes));
}

#[test]
fn malformed_missing_traversing_and_corrupted_payloads_are_rejected() {
    let temporary = TemporaryDirectory::new();
    let sdk = temporary.0.join("sdk");
    let good = sdk_fixture(&sdk);
    let artifact = artifact(1);
    let destination = temporary.0.join("deployment");
    for replacement in [
        json!({}),
        json!({"../outside": "0".repeat(64)}),
        json!({"include/coker_runtime.h": "not a hash"}),
    ] {
        let mut value = good.clone();
        value["payload_sha256"] = replacement;
        save_sdk(&sdk, &value);
        assert!(export_deployment(&artifact, &sdk, &destination, "controller").is_err());
        assert!(!destination.exists());
    }
    let mut traversal = good.clone();
    traversal["notices"] = json!(["../outside"]);
    traversal["payload_sha256"]
        .as_object_mut()
        .unwrap()
        .remove("THIRD_PARTY_NOTICES.txt");
    traversal["payload_sha256"]["../outside"] = json!("0".repeat(64));
    save_sdk(&sdk, &traversal);
    assert!(matches!(
        export_deployment(&artifact, &sdk, &destination, "controller"),
        Err(DeploymentError::Sdk(_))
    ));
    save_sdk(&sdk, &good);
    fs::write(sdk.join("lib/libcoker_runtime_ffi.a"), b"corrupted payload").unwrap();
    assert!(matches!(
        export_deployment(&artifact, &sdk, &destination, "controller"),
        Err(DeploymentError::Sdk(_))
    ));
    assert!(!destination.exists());
    fs::remove_file(sdk.join("include/coker_runtime.h")).unwrap();
    assert!(export_deployment(&artifact, &sdk, &destination, "controller").is_err());
}

#[test]
fn destination_and_identifier_boundaries_preserve_unrelated_files() {
    let temporary = TemporaryDirectory::new();
    let sdk = temporary.0.join("sdk");
    sdk_fixture(&sdk);
    let artifact = artifact(1);
    let destination = temporary.0.join("deployment");
    fs::create_dir(&destination).unwrap();
    fs::write(destination.join("user.txt"), b"preserve user content").unwrap();
    assert!(matches!(
        export_deployment(&artifact, &sdk, &destination, "controller"),
        Err(DeploymentError::Destination(_))
    ));
    assert_eq!(
        fs::read(destination.join("user.txt")).unwrap(),
        b"preserve user content"
    );
    for name in [
        "",
        "1controller",
        "bad-name",
        "../controller",
        "_reserved",
        "has__reserved",
        "class",
        "CON",
    ] {
        assert!(matches!(
            export_deployment(&artifact, &sdk, &temporary.0.join("absent"), name),
            Err(DeploymentError::Name(_))
        ));
    }
}

#[test]
fn export_to_current_directory_preserves_and_populates_it() {
    const CHILD_SDK: &str = "COKER_DEPLOYMENT_DOT_TEST_SDK";
    if let Some(sdk) = std::env::var_os(CHILD_SDK) {
        assert_eq!(fs::read_dir(".").unwrap().count(), 0);
        let before = fs::metadata(".").unwrap();
        export_deployment(&artifact(1), Path::new(&sdk), Path::new("."), "controller").unwrap();
        let loaded = coker_bytecode::LoadedArtifact::load_path("controller.coker").unwrap();
        let exported = loaded.validate().unwrap();
        assert_eq!(
            exported
                .validated()
                .inspection()
                .inputs()
                .map(|input| input.length)
                .sum::<usize>(),
            1
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            let after = fs::metadata(".").unwrap();
            assert_eq!((before.dev(), before.ino()), (after.dev(), after.ino()));
        }
        #[cfg(not(unix))]
        let _ = before;
        return;
    }

    let temporary = TemporaryDirectory::new();
    let sdk = temporary.0.join("sdk");
    sdk_fixture(&sdk);
    let cwd = temporary.0.join("cwd");
    fs::create_dir(&cwd).unwrap();
    let test_name = format!(
        "{}::export_to_current_directory_preserves_and_populates_it",
        module_path!().split_once("::").unwrap().1
    );
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", &test_name, "--nocapture"])
        .env(CHILD_SDK, &sdk)
        .current_dir(&cwd)
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "child export failed:\n{}\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn manifest_reports_authoritative_public_zero_and_nonzero_io_requirements() {
    let temporary = TemporaryDirectory::new();
    let sdk = temporary.0.join("sdk");
    sdk_fixture(&sdk);
    for length in [0u16, 3] {
        let artifact = artifact(length);
        let view = artifact.validated().inspection();
        let destination = temporary.0.join(format!("deployment{length}"));
        fs::create_dir(&destination).unwrap();
        let manifest = export_deployment(&artifact, &sdk, &destination, "controller").unwrap();
        assert_eq!(manifest.schema, 2);
        assert!(manifest.link_libraries.is_empty());
        for path in [
            manifest.platform.core_library.as_str(),
            manifest.platform.source.as_str(),
            manifest.platform.selector.as_str(),
            manifest.platform.selected_header.as_str(),
        ]
        .into_iter()
        .chain(manifest.platform.headers.iter().map(String::as_str))
        {
            let bytes = fs::read(destination.join(path)).unwrap();
            assert_eq!(manifest.runtime_payload_sha256[path], hash_bytes(&bytes));
            assert!(manifest.files.iter().any(|file| file == path));
        }
        let info = &manifest.artifact;
        assert_eq!(
            info.workspace_bytes,
            view.workspace_requirements().byte_len as usize
        );
        assert_eq!(
            info.workspace_alignment,
            view.workspace_requirements().alignment as usize
        );
        assert_eq!(info.archive_alignment, view.archive_alignment());
        assert_eq!(info.input_length, length as usize);
        assert_eq!(info.output_length, length as usize);
        assert_eq!(info.inputs.len(), usize::from(length != 0));
        assert_eq!(info.outputs.len(), usize::from(length != 0));
        if length != 0 {
            assert_eq!(info.inputs[0].flat_offset, 0);
            assert_eq!(info.inputs[0].length, length as usize);
            assert_eq!(info.outputs[0].length, length as usize);
        }
    }
}

#[test]
fn generated_file_ancestor_collisions_are_rejected_even_with_intervening_names() {
    let temporary = TemporaryDirectory::new();
    let artifact = artifact(1);
    for (index, nested) in ["controller.c/notice.txt", "CONTROLLER.C/notice.txt"]
        .into_iter()
        .enumerate()
    {
        let sdk = temporary.0.join(format!("sdk{index}"));
        let mut value = sdk_fixture(&sdk);
        // This sibling sorts between controller.c and controller.c/notice.txt,
        // so checking only adjacent sorted filenames would miss the collision.
        for relative in ["controller.c-aux.txt", nested] {
            let path = sdk.join(relative);
            fs::create_dir_all(path.parent().unwrap()).unwrap();
            fs::write(path, b"notice payload").unwrap();
            value["notices"]
                .as_array_mut()
                .unwrap()
                .push(json!(relative));
            value["payload_sha256"][relative] = json!(hash_bytes(b"notice payload"));
        }
        save_sdk(&sdk, &value);
        let destination = temporary.0.join(format!("deployment{index}"));
        assert!(matches!(
            export_deployment(&artifact, &sdk, &destination, "controller"),
            Err(DeploymentError::Sdk(_))
        ));
        assert!(!destination.exists());
    }
}

#[test]
fn autodiff_profile_requires_explicit_sdk_feature() {
    let temporary = TemporaryDirectory::new();
    let sdk = temporary.0.join("sdk");
    let mut value = sdk_fixture(&sdk);
    let bundle = super::sdk::load(&sdk).unwrap();
    assert!(matches!(
        bundle.check_profile(
            BytecodeProfile::Autodiff,
            coker_bytecode::AUTODIFF_BYTECODE_VERSION
        ),
        Err(DeploymentError::Compatibility(_))
    ));
    value["features"] = json!(["freestanding", "autodiff"]);
    save_sdk(&sdk, &value);
    assert!(super::sdk::load(&sdk)
        .unwrap()
        .check_profile(
            BytecodeProfile::Autodiff,
            coker_bytecode::AUTODIFF_BYTECODE_VERSION
        )
        .is_ok());
}

#[cfg(unix)]
#[test]
fn symlink_payload_and_sdk_root_are_rejected() {
    use std::os::unix::fs::symlink;
    let temporary = TemporaryDirectory::new();
    let sdk = temporary.0.join("sdk");
    sdk_fixture(&sdk);
    let destination = temporary.0.join("deployment");
    let artifact = artifact(1);
    let payload = sdk.join("include/coker_runtime.h");
    let outside = temporary.0.join("header");
    fs::rename(&payload, &outside).unwrap();
    symlink(&outside, &payload).unwrap();
    assert!(matches!(
        export_deployment(&artifact, &sdk, &destination, "controller"),
        Err(DeploymentError::Sdk(_))
    ));
    fs::remove_file(&payload).unwrap();
    fs::rename(&outside, &payload).unwrap();
    let alias = temporary.0.join("sdk-alias");
    symlink(&sdk, &alias).unwrap();
    assert!(matches!(
        export_deployment(&artifact, &alias, &destination, "controller"),
        Err(DeploymentError::Sdk(_))
    ));
    assert!(!destination.exists());
}
