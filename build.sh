#!/usr/bin/env bash

# Keep exits local when the script is sourced.
(
    script_dir=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P) || exit 1
    for weight in model.pth resnet50-19c8e357.pth; do
        file="$script_dir/$weight"
        if [[ ! -f "$file" || ! -s "$file" ]] ||
            head -c 64 "$file" | grep -aFq 'version https://git-lfs.github.com/spec/v1'; then
            echo "$weight is missing, empty or a Git LFS pointer. Run 'git lfs pull' in the repository before building." >&2
            exit 1
        fi
    done

    docker build -t noduledetector "$script_dir"
)
