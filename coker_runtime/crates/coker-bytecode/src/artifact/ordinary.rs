#[cfg(feature = "std")]
use super::*;

/// An immutable aligned snapshot of external bytes, without a validity proof.
#[cfg(feature = "std")]
pub struct LoadedArtifact {
    storage: rkyv::util::AlignedVec,
}

#[cfg(feature = "std")]
impl LoadedArtifact {
    /// Loading copies caller bytes once; malformed artifacts are accepted here.
    pub fn from_bytes(bytes: &[u8]) -> Self {
        Self {
            storage: copy_aligned_bytes(bytes),
        }
    }

    /// Reads a private snapshot; subsequent file changes cannot affect it.
    pub fn load_path(path: impl AsRef<std::path::Path>) -> Result<Self, ArtifactLoadError> {
        use std::io::Read;
        let mut file = std::fs::File::open(path)?;
        let mut storage = rkyv::util::AlignedVec::<16>::new();
        loop {
            let start = storage.len();
            storage.resize(start + 8192, 0);
            match file.read(&mut storage[start..]) {
                Ok(0) => {
                    storage.resize(start, 0);
                    break;
                }
                Ok(count) => storage.resize(start + count, 0),
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => {
                    storage.resize(start, 0);
                }
                Err(error) => return Err(error.into()),
            }
        }
        Ok(Self { storage })
    }

    pub fn as_bytes(&self) -> &[u8] {
        self.storage.as_slice()
    }

    /// Establishes validity and transfers the same immutable allocation.
    pub fn validate(self) -> Result<CompiledArtifact, ArtifactLoadError> {
        ValidatedArtifact::validate(self.as_bytes())?;
        Ok(CompiledArtifact {
            storage: self.storage,
        })
    }
}

/// Immutable aligned artifact ownership, shared by compiler output and host loading.
#[cfg(feature = "std")]
pub struct CompiledArtifact {
    storage: rkyv::util::AlignedVec,
}

#[cfg(feature = "std")]
impl CompiledArtifact {
    /// Validates and serializes a compact evaluation module.
    pub fn finalize(module: BytecodeModule) -> Result<Self, BytecodeError> {
        // The owned encoder checks every ordinary/QP semantic invariant and
        // computes the exact capacity before serializing this same source.
        let bytes = crate::encode_module(&module)?;
        let storage = copy_aligned_bytes(&bytes);
        crate::validated::validate_encoded_structure(storage.as_slice())
            .map_err(|error| BytecodeError::Load(alloc::boxed::Box::new(error)))?;
        Ok(Self { storage })
    }

    /// Validates and serializes the distinct complete autodiff profile.
    pub fn finalize_autodiff(module: AutodiffBytecodeModule) -> Result<Self, BytecodeError> {
        // The owned encoder also checks the complete derivative layout. Neither
        // the source nor its encoded bytes can be replaced by a caller between
        // that validation and structural admission of the immutable copy.
        let bytes = crate::encode_autodiff_module(&module)?;
        let storage = copy_aligned_bytes(&bytes);
        crate::validated::validate_encoded_structure(storage.as_slice())
            .map_err(|error| BytecodeError::Load(alloc::boxed::Box::new(error)))?;
        Ok(Self { storage })
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        self.as_bytes().to_vec()
    }
    pub fn as_bytes(&self) -> &[u8] {
        self.storage.as_slice()
    }

    /// Returns a validated inspection/execution view without repeating validation.
    pub fn validated(&self) -> ValidatedArtifact<'_> {
        // SAFETY: explicit external validation established proof for these exact bytes;
        // owned finalizers serialize a fully validated private source, then
        // check this immutable storage's header, alignment and structure.
        unsafe { ValidatedArtifact::from_trusted_bytes(self.as_bytes()) }
    }

    /// Profile-specific raw archive projection; no load-time validation is repeated.
    pub fn view_autodiff(&self) -> Result<&ArchivedAutodiffBytecodeModule, BytecodeError> {
        self.validated().autodiff_module().ok_or_else(|| {
            BytecodeError::Decode("compact artifact does not contain autodiff metadata".into())
        })
    }

    /// Profile-specific raw compact archive projection.
    pub fn view(&self) -> Result<&ArchivedBytecodeModule, BytecodeError> {
        let validated = self.validated();
        if validated.profile() != BytecodeProfile::Standard {
            return Err(BytecodeError::Decode(
                "autodiff artifact is not a compact archive".into(),
            ));
        }
        Ok(validated.module())
    }
}

#[cfg(feature = "std")]
fn copy_aligned_bytes(bytes: &[u8]) -> rkyv::util::AlignedVec {
    let mut storage = rkyv::util::AlignedVec::<16>::with_capacity(bytes.len());
    storage.extend_from_slice(bytes);
    storage
}
