# W3DM — DirectML leaves the field test

**Status:** accepted, 2026-12-24 (user).

This entry changes [ADR-X08T](X08T-amd-eps-rocm-wheels-and-field-test-offer.md) item 6 and
[ADR-6A1Y](6A1Y-field-test-and-amd-eps-consolidation.md) (Z5X7 items 5 and 8), for `directml` only.

## Decision

1. `directml` has `status: ready`. It needs no opt-in, and an application does not call it experimental.
2. No certify report is the evidence. Earlier releases ran DirectML.
3. `recommend()` never gives `directml`: no hardware class lists it. Only an explicit choice of the user runs it.
4. `amdgpu` and `migraphx` stay in the field test.

## Reason

- Item 3: nobody measured DirectML against the CPU on an AMD or an Intel GPU. A slow integrated GPU must not
  replace the CPU without a choice of the user.
