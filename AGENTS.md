# EvoKernels

- Run CI only on intranet Linux via `./scripts/ci_linux.sh`. Never use GitHub Actions.
- Validate GPU changes in the offline container on compatible hardware.
- Keep synthetic cases separate from workload evidence. Never cache outputs or mutate inputs to pass checks.
- Leave admission and independent measurement in Evolith. Compare successors with the approved incumbent.
- Do not change services or publish changes without authorization.
