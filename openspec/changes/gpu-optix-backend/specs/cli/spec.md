## ADDED Requirements

### Requirement: render on an NVIDIA GPU

`crust render` SHALL accept `--device <cpu|optix>`, defaulting to `cpu`. With `optix`,
in a build with the `optix` feature, the render SHALL run on the GPU and write the beauty
EXR and PNG the CPU render would, at exactly `-s` samples per pixel.

#### Scenario: an unbiased GPU render converges to the CPU's image
- **WHEN** a scene of supported features is rendered with `--indirect-clamp 0` on both
  devices, twice each with different frames
- **THEN** the per-pixel relative MSE between a GPU and a CPU render is within 1.25× the
  mean of the two devices' own render-to-render relative MSE

#### Scenario: an approximated feature is named
- **WHEN** a scene with a material, lobe, light or camera the GPU renders only
  approximately is rendered with `--device optix`
- **THEN** one warning line per kind names it and its count before the render starts

#### Scenario: an unsupported request is refused
- **WHEN** a render with RenderProducts, `--region`, volumes or `--checkpoint` is asked
  for with `--device optix`
- **THEN** the command fails with an error naming each, and renders nothing

#### Scenario: a build without the feature
- **WHEN** `--device optix` is passed to a `crust` built without the `optix` feature
- **THEN** the command fails with an error saying so
