use std::sync::{Arc, Barrier};

use datafusion::execution::disk_manager::{DiskManager, DiskManagerBuilder};

fn manager(limit: u64) -> Arc<DiskManager> {
    Arc::new(
        DiskManagerBuilder::default()
            .with_max_temp_directory_size(limit)
            .build()
            .unwrap(),
    )
}

#[test]
fn quota_refusal_preserves_live_files_and_recovers_after_last_drop() {
    let disk = manager(8);
    let mut other = disk.create_tmp_file("another query").unwrap();
    std::fs::write(other.path(), b"1234").unwrap();
    other.update_disk_usage().unwrap();
    let mut large = disk.create_tmp_file("overflowing query").unwrap();
    let path = large.path().to_path_buf();
    std::fs::write(&path, b"12345678").unwrap();
    let clone = large.clone();
    assert!(large.update_disk_usage().is_err());
    assert_eq!(disk.used_disk_space(), 12);
    assert_eq!(large.current_disk_usage(), 8);
    assert_eq!(clone.current_disk_usage(), 8);
    assert!(large.update_disk_usage().is_err());
    assert_eq!(
        disk.used_disk_space(),
        12,
        "repeated refusal must not double count"
    );
    drop(large);
    assert!(path.exists());
    assert_eq!(disk.used_disk_space(), 12);
    drop(clone);
    assert!(!path.exists());
    assert_eq!(
        disk.used_disk_space(),
        4,
        "keep the other query's file charged"
    );
    let mut next = disk.create_tmp_file("next query").unwrap();
    std::fs::write(next.path(), b"1234").unwrap();
    next.update_disk_usage().unwrap();
    assert_eq!(disk.used_disk_space(), 8);
    drop(next);
    drop(other);
    assert_eq!(disk.used_disk_space(), 0);
    assert_eq!(disk.spilling_progress().active_files_count, 0);
}

#[test]
fn concurrent_final_drops_release_bytes_and_file_count() {
    let disk = manager(1024 * 1024);
    for iteration in 0..512 {
        let mut file = disk.create_tmp_file("concurrent cancellation").unwrap();
        std::fs::write(file.path(), b"12345678").unwrap();
        file.update_disk_usage().unwrap();
        let path = file.path().to_path_buf();
        let clone = file.clone();
        let barrier = Barrier::new(2);
        std::thread::scope(|scope| {
            let barrier = &barrier;
            scope.spawn(move || {
                barrier.wait();
                drop(file);
            });
            scope.spawn(move || {
                barrier.wait();
                drop(clone);
            });
        });
        assert!(!path.exists());
        assert_eq!(disk.used_disk_space(), 0, "iteration {iteration}");
        assert_eq!(disk.spilling_progress().active_files_count, 0);
    }
}

#[test]
fn concurrent_clone_updates_do_not_duplicate_bytes() {
    let disk = manager(1024 * 1024);
    for iteration in 0..256 {
        let file = disk.create_tmp_file("shared spill reader").unwrap();
        file.inner().as_file().set_len(64).unwrap();
        let barrier = Barrier::new(4);
        std::thread::scope(|scope| {
            for _ in 0..4 {
                let mut clone = file.clone();
                let barrier = &barrier;
                scope.spawn(move || {
                    barrier.wait();
                    clone.update_disk_usage().unwrap();
                });
            }
        });
        assert_eq!(disk.used_disk_space(), 64, "iteration {iteration}");
        drop(file);
        assert_eq!(disk.used_disk_space(), 0);
        assert_eq!(disk.spilling_progress().active_files_count, 0);
    }
}

#[test]
fn failed_file_creation_does_not_increment_active_files() {
    let disk = manager(1024);
    let file = disk.create_tmp_file("own temporary directory").unwrap();
    let directory = file.path().parent().unwrap().to_path_buf();
    drop(file);
    std::fs::remove_dir(&directory).unwrap();
    assert!(disk.create_tmp_file("directory no longer exists").is_err());
    assert_eq!(disk.spilling_progress().active_files_count, 0);
    assert_eq!(disk.used_disk_space(), 0);
}

#[test]
fn shrinking_a_live_file_returns_only_its_released_bytes() {
    let disk = manager(16);
    let mut file = disk.create_tmp_file("shrinking spill").unwrap();
    file.inner().as_file().set_len(12).unwrap();
    file.update_disk_usage().unwrap();
    let clone = file.clone();
    let mut other = disk.create_tmp_file("other query").unwrap();
    other.inner().as_file().set_len(4).unwrap();
    other.update_disk_usage().unwrap();
    file.inner().as_file().set_len(3).unwrap();
    file.update_disk_usage().unwrap();
    assert_eq!(clone.current_disk_usage(), 3);
    assert_eq!(disk.used_disk_space(), 7);
    drop(file);
    assert_eq!(disk.used_disk_space(), 7);
    drop(clone);
    assert_eq!(disk.used_disk_space(), 4);
    drop(other);
    assert_eq!(disk.used_disk_space(), 0);
}
