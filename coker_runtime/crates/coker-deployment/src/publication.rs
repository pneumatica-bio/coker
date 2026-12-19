//! Handle-relative staging and create-new publication; public output is never rolled back.

use super::{sdk, DeploymentError};
use cap_fs_ext::DirExt;
use cap_std::{
    ambient_authority,
    fs::{Dir, File, OpenOptions},
};
use cap_tempfile::TempDir;
use std::{
    collections::BTreeMap,
    ffi::OsString,
    io,
    path::{Component, Path, PathBuf},
};

#[cfg(test)]
mod tests;

pub(super) struct Destination {
    parent: Dir,
    name: OsString,
    existing: Option<Dir>,
    path: PathBuf,
}

impl Destination {
    pub(super) fn open(path: &Path) -> Result<Self, DeploymentError> {
        // Keep lexical link rejection, including links followed by `..`. This is
        // admission only: every later operation is relative to a pinned handle.
        sdk::check_ancestors(path)?;
        let absolute = std::path::absolute(path)?;
        let mut normalized = PathBuf::new();
        for component in absolute.components() {
            match component {
                Component::CurDir => {}
                Component::ParentDir => {
                    normalized.pop();
                }
                _ => normalized.push(component.as_os_str()),
            }
        }
        let name = normalized
            .file_name()
            .ok_or_else(|| DeploymentError::Destination(path.into()))?
            .to_owned();
        let parent_path = normalized.parent().expect("absolute destination parent");
        let mut root = PathBuf::new();
        let mut components = parent_path.components().peekable();
        while let Some(component) = components.peek() {
            match component {
                Component::Prefix(_) | Component::RootDir => {
                    root.push(component.as_os_str());
                    components.next();
                }
                _ => break,
            }
        }
        // The only ambient open is the filesystem root (including a Windows
        // drive/UNC prefix). Never open an ambient multi-component ancestor.
        let mut parent = Dir::open_ambient_dir(root, ambient_authority())?;
        check_directory(&parent)?;
        for component in components {
            parent = open_directory(&parent, component.as_os_str())?;
        }
        let existing = match open_directory(&parent, &name) {
            Ok(dir) => {
                check_empty(&dir, path)?;
                Some(dir)
            }
            Err(error) if error.kind() == io::ErrorKind::NotFound => None,
            Err(error) => return Err(error.into()),
        };
        Ok(Self {
            parent,
            name,
            existing,
            path: path.into(),
        })
    }

    pub(super) fn stage(&self) -> Result<TempDir, DeploymentError> {
        // In particular, `.` is resolved before choosing this sibling staging
        // directory, so staging never makes an admitted empty destination nonempty.
        Ok(TempDir::new_in(&self.parent)?)
    }

    pub(super) fn publish(&self, stage: &Dir, files: &[String]) -> Result<(), DeploymentError> {
        let root = match &self.existing {
            Some(dir) => dir.try_clone()?,
            None => {
                match self.parent.create_dir(&self.name) {
                    Ok(()) => {}
                    Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                    Err(error) => return Err(error.into()),
                }
                open_directory(&self.parent, &self.name)?
            }
        };
        check_empty(&root, &self.path)?;
        let mut publication = Publication::new(root);
        for relative in files {
            publication.copy_file(stage, relative)?;
        }
        // A failure leaves all published files (including a partially copied
        // file) and directories untouched. Path ownership cannot be recovered
        // from a name: another writer may already have replaced any such entry.
        Ok(())
    }
}

fn check_empty(dir: &Dir, path: &Path) -> Result<(), DeploymentError> {
    match dir.entries()?.next() {
        None => Ok(()),
        Some(Ok(_)) => Err(DeploymentError::Destination(path.into())),
        Some(Err(error)) => Err(error.into()),
    }
}

fn open_directory(parent: &Dir, name: impl AsRef<Path>) -> io::Result<Dir> {
    let directory = parent.open_dir_nofollow(name)?;
    check_directory(&directory)?;
    Ok(directory)
}

fn check_directory(directory: &Dir) -> io::Result<()> {
    let metadata = directory.dir_metadata()?;
    if !metadata.is_dir() || metadata.is_symlink() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "linked or non-directory deployment component",
        ));
    }
    #[cfg(windows)]
    {
        use cap_std::fs::MetadataExt;
        // Windows nofollow rejects symlinks, but other reparse tags must also
        // be rejected. Inspect the opened handle, never recheck a mutable path.
        if MetadataExt::file_attributes(&metadata) & 0x400 != 0 {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "reparse deployment directory",
            ));
        }
    }
    Ok(())
}

pub(super) struct Publication {
    root: Dir,
    directories: BTreeMap<PathBuf, Dir>,
}

impl Publication {
    pub(super) fn new(root: Dir) -> Self {
        Self {
            root,
            directories: BTreeMap::new(),
        }
    }

    fn directory(&mut self, path: &Path) -> Result<&Dir, DeploymentError> {
        if path.as_os_str().is_empty() {
            return Ok(&self.root);
        }
        let mut missing = Vec::new();
        let mut ancestor = path;
        while !ancestor.as_os_str().is_empty() && !self.directories.contains_key(ancestor) {
            missing.push(ancestor);
            ancestor = ancestor.parent().expect("relative directory parent");
        }
        for relative in missing.into_iter().rev() {
            let parent_path = relative.parent().expect("relative directory parent");
            let parent = if parent_path.as_os_str().is_empty() {
                &self.root
            } else {
                &self.directories[parent_path]
            };
            let name = relative.file_name().expect("relative directory name");
            match parent.create_dir(name) {
                Ok(()) => {}
                Err(error) if error.kind() == io::ErrorKind::AlreadyExists => {}
                Err(error) => return Err(error.into()),
            }
            let directory = open_directory(parent, name)?;
            self.directories.insert(relative.to_owned(), directory);
        }
        Ok(&self.directories[path])
    }

    pub(super) fn create_file(&mut self, relative: &str) -> Result<File, DeploymentError> {
        // Callers supply paths admitted by validate_portable_paths before staging.
        let path = Path::new(relative);
        let parent = self.directory(path.parent().expect("relative file parent"))?;
        Ok(parent.open_with(
            path.file_name().expect("relative file name"),
            OpenOptions::new().write(true).create_new(true),
        )?)
    }

    fn copy_file(&mut self, stage: &Dir, relative: &str) -> Result<(), DeploymentError> {
        let path = Path::new(relative);
        let mut components = path.parent().expect("relative file parent").components();
        let source_directory = match components.next() {
            Some(component) => {
                let mut directory = open_directory(stage, component.as_os_str())?;
                for component in components {
                    directory = open_directory(&directory, component.as_os_str())?;
                }
                Some(directory)
            }
            None => None,
        };
        let source_parent = source_directory.as_ref().unwrap_or(stage);
        let mut input = source_parent.open(path.file_name().expect("relative file name"))?;
        let mut target = self.create_file(relative)?;
        io::copy(&mut input, &mut target)?;
        Ok(())
    }
}
