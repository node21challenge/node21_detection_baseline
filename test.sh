#!/usr/bin/env bash

(
    script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || exit 1
    bash "$script_dir/build.sh" || exit 1

    # Keep stale results from another run out of this comparison.
    output=$(docker volume create) || exit 1
    trap 'docker volume rm "$output" >/dev/null' EXIT

    docker run --rm --memory=8g \
        -v "$script_dir/test:/input:ro" \
        -v "$output:/output" \
        noduledetector || exit 1

    docker run --rm \
        -v "$output:/output:ro" \
        -v "$script_dir/test:/input:ro" \
        python:3.7-slim python3 -c '
import json
import sys

with open("/output/nodules.json") as f:
    result = json.load(f)
print(json.dumps(result, indent=4))
with open("/input/expected_output.json") as f:
    expected = json.load(f)
if result != expected:
    sys.exit("Expected output was not found...")
' || exit 1

    echo "Tests successfully passed..."
)
