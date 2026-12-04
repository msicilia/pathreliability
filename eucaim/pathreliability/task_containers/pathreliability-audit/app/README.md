# Application

The application is the Python package `pathreliability`, version 0.3.0. Its source is the
repository https://github.com/msicilia/pathreliability at tag `v0.3.0`; `../dockerfile` is that
repository's `Dockerfile` and is built with the repository root as context:

```bash
git clone --branch v0.3.0 https://github.com/msicilia/pathreliability && cd pathreliability
docker build --build-arg VERSION=0.3.0 --build-arg REVISION=$(git rev-parse HEAD) \
    -t pathreliability:0.3.0 .
```

The built image is published at `ghcr.io/msicilia/pathreliability:0.3.0` and, once the
provider credentials are issued, at
`harbor.eucaim.cancerimage.eu/processing-tools/pathreliability:0.3.0`.
