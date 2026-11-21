# 5. Install separately hashed migration code outside the frozen source tree.
MIGRATION_DIR = CAMPAIGN_DIR / "hardware_migrations/a100-40gb-to-80gb-20261114"
MIGRATION_PAYLOAD_SHA256 = '917317efaed7079113bcc2c92b186d7bac922911b57b6004f1e90e01e42e3067'
MIGRATION_SCRIPT_SHA256 = {'lora_a10080_resume.py': 'a02dd059f0259eab1784f9b35fe9959ec71c180da23b203ca3a598a1590c6dc5', 'lora_a10080_eval.py': 'b1b9530c32b2d2be80727373a9174d515d667470b8c953ad5bc14d6c4d2abb12', 'lora_a10080_verify.py': '0b9bf13306ca9556d746020d2e03ae0d60018c9778cb3c3544a98f6efb01bc20'}
payload_path = MIGRATION_DIR / "payload.zip"
payload_bytes = payload_path.read_bytes() if payload_path.is_file() else Path("/content/lora_a10080_payload_20261114.zip").read_bytes()
if hashlib.sha256(payload_bytes).hexdigest() != MIGRATION_PAYLOAD_SHA256:
    raise ValueError("Migration package bytes changed")
freeze_bytes(payload_path, payload_bytes)
with zipfile.ZipFile(io.BytesIO(payload_bytes)) as archive:
    if sorted(archive.namelist()) != sorted(MIGRATION_SCRIPT_SHA256):
        raise ValueError("Unexpected migration package files")
    for name, digest in MIGRATION_SCRIPT_SHA256.items():
        content = archive.read(name)
        if hashlib.sha256(content).hexdigest() != digest:
            raise ValueError("Migration script checksum mismatch: " + name)
        freeze_bytes(MIGRATION_DIR / "code" / name, content)
MIGRATION_SCRIPT = MIGRATION_DIR / "code/lora_a10080_resume.py"
print("Verified separate migration code:", MIGRATION_SCRIPT)
