use super::super::tests::TemporaryDirectory;
use super::*;
use std::fs;

#[test]
fn failed_publication_preserves_replacements_and_collisions() {
    let temporary = TemporaryDirectory::new();
    let root = temporary.0.join("deployment");
    fs::create_dir(&root).unwrap();
    let destination = Destination::open(&root).unwrap();
    let stage = destination.stage().unwrap();
    stage.write("first", b"published output").unwrap();
    stage.write("later", b"later output").unwrap();
    let root_handle =
        cap_std::fs::Dir::open_ambient_dir(&root, cap_std::ambient_authority()).unwrap();
    let mut publication = Publication::new(root_handle);
    publication.copy_file(&stage, "first").unwrap();

    fs::rename(root.join("first"), root.join("saved")).unwrap();
    fs::write(root.join("first"), b"unrelated replacement").unwrap();
    fs::write(root.join("later"), b"unrelated collision").unwrap();
    assert!(publication.copy_file(&stage, "later").is_err());
    drop(publication);

    assert_eq!(
        fs::read(root.join("first")).unwrap(),
        b"unrelated replacement"
    );
    assert_eq!(
        fs::read(root.join("later")).unwrap(),
        b"unrelated collision"
    );
    assert_eq!(fs::read(root.join("saved")).unwrap(), b"published output");
}

#[cfg(unix)]
#[test]
fn destination_handle_confines_publication_after_path_replacement() {
    use std::os::unix::fs::symlink;

    let temporary = TemporaryDirectory::new();
    let root = temporary.0.join("deployment");
    fs::create_dir(&root).unwrap();
    let destination = Destination::open(&root).unwrap();
    let stage = destination.stage().unwrap();
    stage.write("output", b"published output").unwrap();
    let outside = temporary.0.join("outside");
    fs::create_dir(&outside).unwrap();
    fs::write(outside.join("sentinel"), b"outside content").unwrap();
    let admitted = temporary.0.join("admitted");
    fs::rename(&root, &admitted).unwrap();
    symlink(&outside, &root).unwrap();

    let result = destination.publish(&stage, &["output".into()]);
    assert_eq!(
        fs::read(outside.join("sentinel")).unwrap(),
        b"outside content"
    );
    assert_eq!(fs::read_dir(&outside).unwrap().count(), 1);
    if result.is_ok() {
        assert_eq!(
            fs::read(admitted.join("output")).unwrap(),
            b"published output"
        );
    }
}

#[cfg(unix)]
#[test]
fn cached_subdirectory_handle_confines_later_copies() {
    use std::os::unix::fs::symlink;

    let temporary = TemporaryDirectory::new();
    let root = temporary.0.join("deployment");
    fs::create_dir(&root).unwrap();
    let destination = Destination::open(&root).unwrap();
    let stage = destination.stage().unwrap();
    stage.create_dir("nested").unwrap();
    stage.write("nested/first", b"first output").unwrap();
    stage.write("nested/second", b"second output").unwrap();
    let root_handle =
        cap_std::fs::Dir::open_ambient_dir(&root, cap_std::ambient_authority()).unwrap();
    let mut publication = Publication::new(root_handle);
    publication.copy_file(&stage, "nested/first").unwrap();
    let outside = temporary.0.join("outside");
    fs::create_dir(&outside).unwrap();
    fs::write(outside.join("sentinel"), b"outside content").unwrap();
    let admitted = root.join("admitted");
    fs::rename(root.join("nested"), &admitted).unwrap();
    symlink(&outside, root.join("nested")).unwrap();

    publication.copy_file(&stage, "nested/second").unwrap();
    drop(publication);
    assert_eq!(fs::read(admitted.join("first")).unwrap(), b"first output");
    assert_eq!(fs::read(admitted.join("second")).unwrap(), b"second output");
    assert_eq!(
        fs::read(outside.join("sentinel")).unwrap(),
        b"outside content"
    );
    assert_eq!(fs::read_dir(&outside).unwrap().count(), 1);
}
