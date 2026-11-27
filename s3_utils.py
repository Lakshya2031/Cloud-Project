import json
import uuid
from datetime import datetime, timezone

from botocore.client import BaseClient


def upload_submission_to_s3(
    s3: BaseClient,
    bucket_name: str,
    image_bytes: bytes,
    image_extension: str,
    image_content_type: str,
    predicted_class: str,
    malignant_probability: float,
) -> str:
    if not bucket_name:
        raise ValueError("S3 bucket name is required.")

    submission_id = uuid.uuid4().hex
    prefix = f"submissions/{submission_id}"
    image_key = f"{prefix}/image.{image_extension}"
    result_key = f"{prefix}/prediction.json"

    s3.put_object(
        Bucket=bucket_name,
        Key=image_key,
        Body=image_bytes,
        ContentType=image_content_type,
    )
    result = {
        "submission_id": submission_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "prediction": predicted_class,
        "malignant_probability": malignant_probability,
        "benign_probability": 1.0 - malignant_probability,
        "image_key": image_key,
    }
    s3.put_object(
        Bucket=bucket_name,
        Key=result_key,
        Body=json.dumps(result, indent=2).encode("utf-8"),
        ContentType="application/json",
    )
    return f"s3://{bucket_name}/{prefix}/"
