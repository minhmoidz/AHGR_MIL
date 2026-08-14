import os
import sys

def predict():
    auth_file = os.environ.get("TEST_INFERENCE_AUTH")
    if not auth_file or not os.path.exists(auth_file):
        raise RuntimeError("Test inference requires explicit authorization file via TEST_INFERENCE_AUTH env var.")
    print("Test inference authorized.")

if __name__ == "__main__":
    predict()
