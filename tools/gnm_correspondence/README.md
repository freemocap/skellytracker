# MediaPipe → GNM Head correspondence

`build_mediapipe_to_gnm.py` generates
`skellytracker/core/parametric/gnm/mediapipe_face_to_gnm_head.yaml`. The method
and its QA numbers are described in [PARAMETRIC_FITTING.md](../../PARAMETRIC_FITTING.md).

```bash
python tools/gnm_correspondence/build_mediapipe_to_gnm.py \
    --output-dir skellytracker/core/parametric/gnm --qa-dir tools/gnm_correspondence/qa
```

Regenerate it whenever the GNM model version changes; the fitter rejects a
correspondence built for a different version.

`canonical_face_model.obj` is MediaPipe's canonical face mesh, copied unmodified
from google-ai-edge/mediapipe (`mediapipe/modules/face_geometry/data/`), and is
licensed under the Apache License 2.0, Copyright Google LLC.
[@mediapipeCanonicalFaceModel]
