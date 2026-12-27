#!/usr/bin/env bash

bash "$(dirname -- "${BASH_SOURCE[0]}")/build.sh" &&
    docker save noduledetector | gzip -c > noduledetection.tar.gz
