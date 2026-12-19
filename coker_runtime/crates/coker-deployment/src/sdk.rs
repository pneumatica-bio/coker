use super::{DeploymentError, DeploymentPlatform};
use coker_bytecode::{BytecodeProfile, AUTODIFF_BYTECODE_VERSION, BYTECODE_VERSION};
use serde::Deserialize;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    path::{Component, Path, PathBuf},
};

#[derive(Debug, Deserialize)]
pub(super) struct SdkManifest {
    pub schema: u32,
    pub abi_version: u32,
    pub runtime_version: String,
    pub target: String,
    pub endian: String,
    pub float_bits: u32,
    pub archive_pointer_bits: u32,
    pub host_pointer_bits: u32,
    pub standard_format_version: u16,
    pub autodiff_format_version: u16,
    pub features: Vec<String>,
    pub header: String,
    pub static_library: String,
    pub shared_library: Option<String>,
    pub import_library: Option<String>,
    pub link_libraries: Vec<String>,
    pub platform: DeploymentPlatform,
    pub payload_sha256: BTreeMap<String, String>,
    pub notices: Vec<String>,
    pub license: String,
}

pub(super) struct Bundle {
    pub root: PathBuf,
    pub manifest: SdkManifest,
    pub json: Vec<u8>,
}

pub(super) fn load(root: &Path) -> Result<Bundle, DeploymentError> {
    check_ancestors(root)?;
    let root = fs::canonicalize(root)?;
    if !root.is_dir() {
        return Err(invalid("SDK root is not a directory"));
    }
    let json = fs::read(checked_file(&root, "sdk.json")?)?;
    let manifest: SdkManifest = serde_json::from_slice(&json)?;
    validate(&manifest)?;
    for path in manifest.payload_sha256.keys() {
        checked_file(&root, path)?;
    }
    Ok(Bundle {
        root,
        manifest,
        json,
    })
}

fn invalid(message: impl Into<String>) -> DeploymentError {
    DeploymentError::Sdk(message.into())
}

fn validate(m: &SdkManifest) -> Result<(), DeploymentError> {
    if m.schema != 2 || m.abi_version != 1 {
        return Err(DeploymentError::Compatibility(
            "freestanding SDK schema must be 2 and runtime ABI must be 1".into(),
        ));
    }
    if m.runtime_version != env!("CARGO_PKG_VERSION") {
        return Err(DeploymentError::Compatibility(
            "runtime version differs from deployment version".into(),
        ));
    }
    if m.target.is_empty()
        || !m
            .target
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || b"_-.".contains(&byte))
    {
        return Err(DeploymentError::Compatibility(format!(
            "unsupported target {}",
            m.target
        )));
    }
    if m.endian != "little"
        || m.float_bits != 32
        || m.archive_pointer_bits != 64
        || m.host_pointer_bits != usize::BITS
    {
        return Err(DeploymentError::Compatibility(
            "SDK must use little-endian 64-bit archives, f32 and the deployment host's native pointer layout".into(),
        ));
    }
    if m.standard_format_version != BYTECODE_VERSION
        || m.autodiff_format_version != AUTODIFF_BYTECODE_VERSION
    {
        return Err(DeploymentError::Compatibility(
            "runtime archive schemas differ from bytecode definitions".into(),
        ));
    }
    let features: BTreeSet<_> = m.features.iter().map(String::as_str).collect();
    if features.len() != m.features.len()
        || !features.contains("freestanding")
        || features
            .iter()
            .any(|f| !matches!(*f, "freestanding" | "autodiff"))
    {
        return Err(invalid(
            "features must contain freestanding and optionally autodiff, without duplicates",
        ));
    }
    if m.header != "include/coker_runtime.h" || m.license != "LICENSE.txt" || m.notices.is_empty() {
        return Err(invalid(
            "canonical header, LICENSE.txt and notices are required",
        ));
    }
    let windows = m.target.ends_with("windows-msvc");
    library(&m.static_library, if windows { ".lib" } else { ".a" })?;
    if let Some(shared) = &m.shared_library {
        library(shared, if windows { ".dll" } else { ".so" })?;
        if windows && m.import_library.is_none() {
            return Err(invalid("Windows shared runtime needs an import library"));
        }
    }
    if let Some(import) = &m.import_library {
        if !windows || m.shared_library.is_none() {
            return Err(invalid("import library requires a Windows shared runtime"));
        }
        library(import, ".lib")?;
    }
    if !m.link_libraries.is_empty() {
        return Err(invalid("freestanding SDK link_libraries must be empty"));
    }
    let platform = &m.platform;
    let core_library = if windows {
        "lib/coker_runtime_core.lib"
    } else {
        "lib/libcoker_runtime_core.a"
    };
    if platform.abi_version != 1
        || platform.core_library != core_library
        || platform.selector != "include/coker_platform.h"
        || platform.source != "platform/coker_platform.c"
        || platform.selection_macro != "COKER_PLATFORM_HEADER"
    {
        return Err(invalid(
            "invalid freestanding platform ABI, core library or selector",
        ));
    }
    const REQUIRED_HEADERS: [&str; 4] = [
        "include/coker_platform_portable.h",
        "include/platform/coker_platform_windows.h",
        "include/platform/coker_platform_linux.h",
        "include/platform/coker_platform_generic.h",
    ];
    if REQUIRED_HEADERS
        .iter()
        .any(|header| !platform.headers.iter().any(|p| p == header))
        || !platform.headers.contains(&platform.selected_header)
        || platform
            .headers
            .iter()
            .any(|p| !p.starts_with("include/") || !p.ends_with(".h"))
    {
        return Err(invalid(
            "required platform headers and selected-header membership are missing",
        ));
    }
    let declared = [
        m.header.as_str(),
        m.static_library.as_str(),
        m.license.as_str(),
        platform.core_library.as_str(),
        platform.selector.as_str(),
        platform.source.as_str(),
    ]
    .into_iter()
    .chain(m.shared_library.as_deref())
    .chain(m.import_library.as_deref())
    .chain(m.notices.iter().map(String::as_str))
    .chain(platform.headers.iter().map(String::as_str));
    let mut unique = BTreeSet::new();
    for relative in declared {
        if !unique.insert(relative) {
            return Err(invalid("duplicate SDK payload declaration"));
        }
        if !m.payload_sha256.contains_key(relative) {
            return Err(invalid(format!("missing SHA256 for {relative}")));
        }
    }
    if unique.len() != m.payload_sha256.len() {
        return Err(invalid("unreferenced SDK payload hash"));
    }
    for (relative, hash) in &m.payload_sha256 {
        validate_relative(relative)?;
        if hash.len() != 64
            || !hash
                .bytes()
                .all(|b| b.is_ascii_digit() || (b'a'..=b'f').contains(&b))
        {
            return Err(invalid(format!("invalid SHA256 for {relative}")));
        }
    }
    validate_portable_paths(m.payload_sha256.keys().map(String::as_str))?;
    Ok(())
}

pub(super) fn validate_portable_paths<'a>(
    paths: impl IntoIterator<Item = &'a str>,
) -> Result<(), DeploymentError> {
    let mut portable = BTreeSet::new();
    for path in paths {
        if !portable.insert(path.to_ascii_lowercase()) {
            return Err(invalid("case-insensitive payload path collision"));
        }
    }
    for path in &portable {
        for (index, _) in path.match_indices('/') {
            if portable.contains(&path[..index]) {
                return Err(invalid("payload file/directory path collision"));
            }
        }
    }
    Ok(())
}

fn library(path: &str, extension: &str) -> Result<(), DeploymentError> {
    validate_relative(path)?;
    if !path.starts_with("lib/") || path.split('/').count() != 2 || !path.ends_with(extension) {
        return Err(invalid(format!("invalid named runtime library {path}")));
    }
    Ok(())
}

pub(super) fn validate_relative(relative: &str) -> Result<(), DeploymentError> {
    if relative.is_empty() {
        return Err(invalid("empty payload path"));
    }
    for component in relative.split('/') {
        if component.is_empty()
            || component == "."
            || component == ".."
            || component.ends_with('.')
            || !component
                .bytes()
                .all(|b| b.is_ascii_alphanumeric() || b"_.-".contains(&b))
        {
            return Err(invalid(format!("unsafe payload path {relative}")));
        }
        let stem = component
            .split('.')
            .next()
            .unwrap_or("")
            .to_ascii_uppercase();
        if matches!(stem.as_str(), "CON" | "PRN" | "AUX" | "NUL")
            || (stem.len() == 4
                && (stem.starts_with("COM") || stem.starts_with("LPT"))
                && matches!(stem.as_bytes()[3], b'1'..=b'9'))
        {
            return Err(invalid(format!("reserved payload path {relative}")));
        }
    }
    Ok(())
}

// Check all lexical ancestors before canonicalization: a canonical path alone
// would silently accept an SDK reached through a symlink or directory junction.
pub(super) fn check_ancestors(path: &Path) -> Result<(), DeploymentError> {
    let mut current = if path.is_absolute() {
        PathBuf::new()
    } else {
        std::env::current_dir()?
    };
    for component in path.components() {
        match component {
            Component::Prefix(_) => {
                current.push(component.as_os_str());
                continue;
            }
            Component::CurDir => continue,
            Component::ParentDir => {
                current.pop();
            }
            _ => current.push(component.as_os_str()),
        }
        match fs::symlink_metadata(&current) {
            Ok(metadata) if is_link(&metadata) => {
                return Err(invalid(format!(
                    "symlink/reparse path {}",
                    current.display()
                )))
            }
            Ok(_) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => return Err(error.into()),
        }
    }
    Ok(())
}

pub(super) fn checked_file(root: &Path, relative: &str) -> Result<PathBuf, DeploymentError> {
    validate_relative(relative)?;
    let path = root.join(relative);
    check_ancestors(&path)?;
    let metadata = fs::symlink_metadata(&path)?;
    if !metadata.is_file() || is_link(&metadata) || metadata.len() == 0 {
        return Err(invalid(format!(
            "not a nonempty regular payload file: {relative}"
        )));
    }
    Ok(path)
}

fn is_link(metadata: &fs::Metadata) -> bool {
    #[cfg(windows)]
    {
        use std::os::windows::fs::MetadataExt;
        // Windows directory junctions and other reparse paths must not silently
        // bypass the same rule used for ordinary Unix symlinks.
        metadata.file_attributes() & 0x400 != 0
    }
    #[cfg(not(windows))]
    {
        metadata.file_type().is_symlink()
    }
}

impl Bundle {
    pub(super) fn check_profile(
        &self,
        profile: BytecodeProfile,
        version: u16,
    ) -> Result<(), DeploymentError> {
        let m = &self.manifest;
        let supported = match profile {
            BytecodeProfile::Standard => m.standard_format_version == version,
            BytecodeProfile::Autodiff => {
                m.autodiff_format_version == version && m.features.iter().any(|f| f == "autodiff")
            }
        };
        if !supported {
            return Err(DeploymentError::Compatibility(
                "runtime does not support artifact profile/schema".into(),
            ));
        }
        Ok(())
    }
}
