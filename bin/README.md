# Prebuilt `strata-split-2-sm75` Binary Directory

If you already pulled the official upstream image `ghcr.io/niko1221/strata:0.2.31-cuda13` and want to run the **host-mount (`-v`) Compose files** without downloading a new 6.7 GB image, download the `62 MB` optimized binary from GitHub Release into this directory:

```bash
curl -L -o bin/strata-split-2-sm75 \
  https://github.com/NaZawsze/strata-sm75/releases/download/v0.2.31-sm75/strata-split-2-sm75
chmod +x bin/strata-split-2-sm75
```

Or build it from source (`engine/src/split/src`) with CMake/Ninja (`-DSTRATA_SPLIT_ARCH=75 -DSTRATA_SPLIT_CARDS=2`) and copy `strata-split-2` to `bin/strata-split-2-sm75`.
