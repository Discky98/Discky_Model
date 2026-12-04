import os
from hashlib import sha256
from app.config import UPLOADS_DIR


def archive_upload(filename, raw):
    endpoint = os.getenv("AWS_ENDPOINT_URL_S3")
    if not endpoint:
        (UPLOADS_DIR / filename).write_bytes(raw)
        return
    import boto3
    from botocore.config import Config

    client = boto3.client("s3", endpoint_url=endpoint,
        region_name=os.getenv("AWS_REGION") or os.getenv("AWS_DEFAULT_REGION") or "us-east-1",
        config=Config(s3={"addressing_style": "path"}, request_checksum_calculation="when_required"))
    target = dict(Bucket="uploads", Key=f"documents/{sha256(raw).hexdigest()}/{filename}")
    client.put_object(**target, Body=raw)
    with client.get_object(**target)["Body"] as stream:
        if stream.read() != raw:
            raise IOError("Stored document failed verification")
