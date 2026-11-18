import hashlib

from d3p.common.manifest import build_manifest, read_manifest, sha256_file, verify_manifest, write_manifest


def make_tree(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "a" / "one.bin").write_bytes(b"hello")
    (tmp_path / "two.txt").write_text("world")
    return tmp_path


def test_sha256_matches_hashlib(tmp_path):
    root = make_tree(tmp_path)
    assert sha256_file(root / "two.txt") == hashlib.sha256(b"world").hexdigest()


def test_roundtrip_verifies_clean(tmp_path):
    root = make_tree(tmp_path)
    m = build_manifest(root)
    write_manifest(m, tmp_path / "m.yaml")
    assert [e["path"] for e in read_manifest(tmp_path / "m.yaml")["files"]] == ["a/one.bin", "two.txt"]
    assert verify_manifest(read_manifest(tmp_path / "m.yaml"), root) == []


def test_modified_file_is_detected(tmp_path):
    root = make_tree(tmp_path)
    m = build_manifest(root)
    (root / "two.txt").write_text("worle")          # same size, different content
    assert verify_manifest(m, root) == ["checksum differs: two.txt"]


def test_size_change_is_detected(tmp_path):
    root = make_tree(tmp_path)
    m = build_manifest(root)
    (root / "two.txt").write_text("world!")
    assert verify_manifest(m, root)[0].startswith("size differs: two.txt")


def test_missing_file_is_detected(tmp_path):
    root = make_tree(tmp_path)
    m = build_manifest(root)
    (root / "a" / "one.bin").unlink()
    assert verify_manifest(m, root) == ["missing: a/one.bin"]


def test_unlisted_file_is_detected_when_asked(tmp_path):
    root = make_tree(tmp_path)
    m = build_manifest(root)
    (root / "extra.txt").write_text("x")
    assert verify_manifest(m, root) == []
    assert verify_manifest(m, root, check_unlisted=True) == ["unlisted: extra.txt"]
