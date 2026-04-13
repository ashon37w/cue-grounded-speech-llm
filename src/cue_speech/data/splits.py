import hashlib


def assign_split(sample_id: str) -> str:
    bucket = int(hashlib.md5(sample_id.encode("utf-8")).hexdigest(), 16) % 10
    if bucket == 0:
        return "test"
    if bucket == 1:
        return "dev"
    return "train"
