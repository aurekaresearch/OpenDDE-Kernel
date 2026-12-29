"""Serialize wheel RECORD independently of archive layout and file permissions."""
import base64
import csv
import hashlib
import io


def wheel_record(members, record_path, *, lineterminator):
    stream = io.StringIO(newline="")
    writer = csv.writer(stream, lineterminator=lineterminator)
    for path, content in sorted(members.items()):
        digest = base64.urlsafe_b64encode(hashlib.sha256(content).digest()).rstrip(b"=").decode()
        writer.writerow((path, "sha256=" + digest, len(content)))
    writer.writerow((record_path, "", ""))
    return stream.getvalue().encode()
