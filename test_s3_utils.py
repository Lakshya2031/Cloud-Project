import json
import unittest

from s3_utils import upload_submission_to_s3


class FakeS3Client:
    def __init__(self) -> None:
        self.objects: list[dict[str, object]] = []

    def put_object(self, **kwargs: object) -> None:
        self.objects.append(kwargs)


class UploadSubmissionTests(unittest.TestCase):
    def test_uploads_image_and_prediction_under_one_submission_prefix(self) -> None:
        s3 = FakeS3Client()

        location = upload_submission_to_s3(
            s3, "private-bucket", b"image-data", "png", "image/png", "Benign", 0.2
        )

        self.assertEqual(len(s3.objects), 2)
        image, prediction = s3.objects
        self.assertEqual(image["Bucket"], "private-bucket")
        self.assertEqual(image["Body"], b"image-data")
        self.assertEqual(image["ContentType"], "image/png")
        self.assertEqual(prediction["ContentType"], "application/json")
        image_prefix = image["Key"].rsplit("/", 1)[0]
        prediction_prefix = prediction["Key"].rsplit("/", 1)[0]
        self.assertEqual(image_prefix, prediction_prefix)
        self.assertEqual(location, f"s3://private-bucket/{image_prefix}/")

        result = json.loads(prediction["Body"])
        self.assertEqual(result["prediction"], "Benign")
        self.assertEqual(result["malignant_probability"], 0.2)
        self.assertAlmostEqual(result["benign_probability"], 0.8)
        self.assertEqual(result["image_key"], image["Key"])

    def test_missing_bucket_fails_before_uploading(self) -> None:
        s3 = FakeS3Client()

        with self.assertRaisesRegex(ValueError, "bucket name is required"):
            upload_submission_to_s3(
                s3, "", b"image-data", "png", "image/png", "Benign", 0.2
            )

        self.assertEqual(s3.objects, [])


if __name__ == "__main__":
    unittest.main()
