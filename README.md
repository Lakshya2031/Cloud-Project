# Skin Lesion Classifier

A Streamlit application that classifies an uploaded skin-lesion image as
**Benign** or **Malignant** using a trained binary CNN. The prediction is an
educational demonstration only; it is not a medical diagnosis or a substitute
for professional care.

## Features

- Accepts JPEG, PNG, BMP, and WebP images.
- Resizes images to 224 x 224 pixels and normalizes pixel values before
  inference.
- Displays the predicted class and the model score for the malignant class.
- Uploads the original image and a JSON prediction record to S3 only after the
  user gives consent.
- Uses the AWS SDK credential provider chain; AWS keys are not stored in the
  source code.

## Project files

- `app.py` - Streamlit interface, image preprocessing, model construction, and
  inference.
- `s3_utils.py` - Uploads the image and prediction metadata to S3.
- `complete_base_cnn_weights.weights.h5` - Weights loaded by the application.
- `complete_base_cnn.keras` - Saved model artifact; the Streamlit app currently
  reconstructs the model and loads the weights file above.
- `Copy_of_ADL_Project.ipynb` - Model training and evaluation notebook.
- `complete_model_results.json` - Stored model metrics (see the evaluation
  note below).
- `Dockerfile` - Container build and Streamlit launch configuration.
- `test_s3_utils.py` - Offline tests for the S3 upload helper.

## Run locally

Use Python 3.10 or a compatible environment, install dependencies, and set the
bucket and AWS region. Configure AWS credentials through an AWS profile, an
IAM role, or another boto3-supported provider.

```powershell
python -m pip install -r requirements.txt
$env:S3_BUCKET_NAME = "your-private-bucket"
$env:AWS_REGION = "your-aws-region"
streamlit run app.py
```

Open `http://localhost:8501`.

The app performs inference without uploading the image if the user does not
check the S3 consent box. For an accepted submission, it stores the image and
`prediction.json` under the same `submissions/<generated-id>/` prefix. It does
not store the original filename.

## S3 permissions and privacy

Keep the S3 bucket private. The application identity needs `s3:PutObject` on
`arn:aws:s3:::your-private-bucket/submissions/*`. For AWS-hosted deployments,
use an IAM role attached to the compute service instead of long-lived access
keys. Configure encryption, retention, and access logging to meet your
requirements.

The app does not provide user authentication. Do not expose it to the public
internet without adding suitable authentication and HTTPS. For a restricted
test deployment, limit inbound TCP port 8501 in the EC2 security group to
trusted IP addresses rather than `0.0.0.0/0`.

## Run with Docker

Build the image from the project directory:

```bash
docker build -t skin-lesion-app .
```

Run it with the bucket and region configured. Ensure the container can access
the AWS identity assigned to its host:

```bash
docker run --rm -p 8501:8501 \
  -e S3_BUCKET_NAME=your-private-bucket \
  -e AWS_REGION=your-aws-region \
  skin-lesion-app
```

Open `http://localhost:8501`.

### Pull from Amazon ECR on EC2

The EC2 instance role needs permission to pull from ECR as well as the S3
permission described above. Replace the placeholders with your ECR details:

```bash
aws ecr get-login-password --region REGION \
  | sudo docker login --username AWS --password-stdin ACCOUNT_ID.dkr.ecr.REGION.amazonaws.com
sudo docker pull ACCOUNT_ID.dkr.ecr.REGION.amazonaws.com/REPOSITORY:TAG
sudo docker run -d --name skin-lesion-app --restart unless-stopped \
  -p 8501:8501 \
  -e S3_BUCKET_NAME=your-private-bucket \
  -e AWS_REGION=your-aws-region \
  ACCOUNT_ID.dkr.ecr.REGION.amazonaws.com/REPOSITORY:TAG
```

Allow inbound TCP port 8501 only from the intended client IPs. For production
use, put the app behind an HTTPS endpoint and add authentication.

## Evaluation note

The notebook's displayed test evaluation and `complete_model_results.json`
contain different metric values. Recompute the metrics against the exact
weights used in deployment before treating either set as definitive.

## Tests

Run the S3 helper tests:

```powershell
python -m unittest test_s3_utils
```
