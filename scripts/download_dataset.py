from datasets import load_dataset

REPO = "yongminyoo91/patscout"
REVISION = "v1.0.1"

dataset = load_dataset(
    REPO,
    revision=REVISION
)

print(dataset)
