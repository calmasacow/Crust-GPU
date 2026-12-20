use crust_core::{Scene, Vec3A};
use std::path::PathBuf;

/// A scene of this crate's own (`tests/scenes/`), else the repository's.
fn sample(name: &str) -> PathBuf {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let own = dir.join("tests/scenes").join(name);
    if own.exists() {
        return own;
    }
    dir.join("../../samples").join(name)
}

#[test]
fn flattens_cornellbox() {
    let scene = Scene::from_usd(&sample("cornellbox.usda")).expect("cornellbox");
    let flat = crust_gpu::FlatScene::from_scene(&scene);
    assert_eq!(flat.materials.len(), scene.world.count());
    assert!(!flat.triangles.is_empty());
    assert!(
        flat.triangles
            .iter()
            .all(|t| (t.material as usize) < flat.materials.len())
    );
    // Every top-level vertex lies inside the world's bounds; every normal is unit.
    let b = scene.world.bounds().expect("non-empty world");
    for t in &flat.triangles[..flat.top_triangles] {
        for v in t.p {
            for k in 0..3 {
                assert!(
                    v[k] >= b.minimum[k] - 1e-3 && v[k] <= b.maximum[k] + 1e-3,
                    "{v:?} outside bounds"
                );
            }
        }
        for n in t.n {
            let len = (n[0] * n[0] + n[1] * n[1] + n[2] * n[2]).sqrt();
            assert!((len - 1.0).abs() < 1e-4, "normal {n:?}");
        }
    }
    assert!(
        flat.triangles.windows(2).all(|w| w[0].mask <= w[1].mask),
        "sorted by mask"
    );
    assert_eq!(flat.triangle_bytes().len(), flat.triangles.len() * 112);
    assert_eq!(flat.material_bytes().len(), flat.materials.len() * 176);
    // The dome: a map, its tables, and nothing else lit.
    let l = &flat.lights;
    assert_eq!(l.env.len(), l.env_w * l.env_h);
    assert_eq!(l.env_marginal.len(), l.env_h + 1);
    assert!(l.emitters.is_empty() && l.p_emitters == 0.0 && l.p_infinite == 1.0);
}

/// The dome's sampling density integrates to one over the sphere.
#[test]
fn env_pdf_is_normalised() {
    use std::f32::consts::PI;
    let scene = Scene::from_usd(&sample("domelight.usda")).expect("domelight");
    let l = crust_gpu::FlatScene::from_scene(&scene).lights;
    let (w, h) = (l.env_w, l.env_h);
    let mut integral = 0.0f64;
    for y in 0..h {
        let theta = (y as f32 + 0.5) / h as f32 * PI;
        let sin = theta.sin();
        for x in 0..w {
            // pdf_ω = pdf_uv / (2π² sinθ), dω = 2π² sinθ du dv
            integral += (l.env_pdf_uv[y * w + x] / (w * h) as f32) as f64;
            let _ = sin;
        }
    }
    assert!((integral - 1.0).abs() < 1e-3, "∫pdf = {integral}");
    assert_eq!(l.distant.len(), 1, "the sun");
    let d = l.distant[0];
    assert!(
        d.cos_max < 1.0 && d.cos_max > 0.99,
        "a small cone: {}",
        d.cos_max
    );
    // 1/pdf is the cone's solid angle.
    assert!((1.0 / d.pdf - 2.0 * PI * (1.0 - d.cos_max)).abs() < 1e-6 * (1.0 / d.pdf).max(1.0));
}

#[test]
fn emitters_carry_a_power_distribution() {
    let scene = Scene::from_usd(&sample("rectlight.usda")).expect("rectlight");
    let l = crust_gpu::FlatScene::from_scene(&scene).lights;
    assert!(!l.emitters.is_empty());
    assert_eq!(l.emitter_cdf.len(), l.emitters.len() + 1);
    assert_eq!(*l.emitter_cdf.last().unwrap(), 1.0);
    let sum: f32 = l.tri_pmf.iter().sum();
    assert!((sum - 1.0).abs() < 1e-5, "pmf sums to {sum}");
    assert_eq!(l.p_emitters, 1.0);
}

#[cfg(feature = "optix")]
mod optix {
    use super::*;
    use crust_core::{Buffer, Renderer, Vec3A};

    /// Per-pixel relative squared error of `a` against `b`.
    fn rel_mse(a: &Buffer, b: &Buffer) -> f64 {
        let (w, h) = a.size();
        let mut e = 0.0f64;
        for y in 0..h {
            for x in 0..w {
                let (p, q) = (a.get_pixel(x, y), b.get_pixel(x, y));
                let d = p - q;
                e += (d.dot(d) / (q.dot(q) + 1e-2)) as f64;
            }
        }
        e / (w * h) as f64
    }

    /// GPU vs CPU on one scene, both unbiased (`--indirect-clamp 0`). Two
    /// renders a side give each one's noise floor; an unbiased GPU sits at
    /// their mean, a bias (or a misplaced image) above it.
    fn matches_cpu(name: &str, w: usize, h: usize, spp: u32) {
        // Textures decoded as the CLI decodes them: without a loader every
        // texture reads its fallback on both sides, and the test would pass
        // without sampling one.
        let assets = crust_assets::FileAssets::new();
        let scene = Scene::from_usd_with_assets(&sample(name), &assets).expect(name);
        let flat = crust_gpu::FlatScene::from_scene(&scene);
        eprintln!(
            "{name}: {} tris, {} textures ({} texels), {:?}",
            flat.triangles.len(),
            flat.textures.textures.len(),
            flat.textures.texels.len(),
            flat.unsupported
        );
        let settings = scene
            .settings
            .with_resolution(w, h)
            .with_samples_per_pixel(spp)
            .with_adaptive_sampling(spp, 0.0)
            .with_indirect_clamp(0.0);
        let launch = |seed| crust_gpu::optix::Launch {
            width: w as u32,
            height: h as u32,
            spp,
            max_depth: settings.max_depth(),
            seed,
            clamp: None,
            pixel_span: flat.pixel_span(w as u32, h as u32),
        };
        let t = std::time::Instant::now();
        let gpu = crust_gpu::optix::render(&flat, launch(0)).expect("optix render");
        let gpu_secs = t.elapsed().as_secs_f32();
        let gpu2 = crust_gpu::optix::render(&flat, launch(1)).expect("optix render");
        let t = std::time::Instant::now();
        let mut r = Renderer::new(scene.camera, scene.world, scene.lights, settings);
        let cpu = r.render();
        let cpu_secs = t.elapsed().as_secs_f32();
        r.reconfigure(settings.with_frame(1));
        let cpu2 = r.render();

        let (cross, cpu_noise, gpu_noise) = (
            rel_mse(&gpu, &cpu),
            rel_mse(&cpu2, &cpu),
            rel_mse(&gpu2, &gpu),
        );
        let mean = |b: &Buffer| {
            let mut s = Vec3A::ZERO;
            for y in 0..h {
                for x in 0..w {
                    s += b.get_pixel(x, y);
                }
            }
            s / (w * h) as f32
        };
        eprintln!(
            "{name}: relMSE gpu-cpu {cross:.3e}, cpu-cpu {cpu_noise:.3e}, gpu-gpu {gpu_noise:.3e}; \
             mean gpu {} cpu {}; gpu {gpu_secs:.2}s cpu {cpu_secs:.2}s",
            mean(&gpu),
            mean(&cpu)
        );
        // Independent unbiased estimates: E|g-c|² = σ²_g + σ²_c, and each
        // floor is twice its own variance.
        let expect = 0.5 * (cpu_noise + gpu_noise);
        assert!(
            cross < 1.25 * expect,
            "{name}: per-pixel error {cross} vs noise {expect}"
        );
    }

    /// Cutouts: a glTF leaf card's alpha mask (MaterialX opacity program),
    /// a translucent OpenPBR ghost (constant opacity).
    #[test]
    #[ignore = "needs an NVIDIA GPU with OptiX"]
    fn cutout() {
        matches_cpu("materialx_cutout.usda", 128, 72, 512);
    }

    /// Every UsdLux light: a shaped spot (cone, softness, focus), an IES
    /// fixture, a textured window card, disk, tube, ellipsoid, dome.
    #[test]
    #[ignore = "needs an NVIDIA GPU with OptiX"]
    fn usdlux() {
        matches_cpu("usdlux.usda", 128, 72, 512);
    }

    #[test]
    #[ignore = "needs an NVIDIA GPU with OptiX"]
    fn cornellbox() {
        matches_cpu("cornellbox.usda", 128, 96, 1024);
    }

    /// Native and point instancing, nested, with multi-material prototypes.
    #[test]
    #[ignore = "needs an NVIDIA GPU with OptiX"]
    fn nested_instancing() {
        matches_cpu("nested_instancing.usda", 128, 96, 512);
    }

    /// OpenPBR spheres: metal, plastic, a coated car paint, and the lobes
    /// the GPU drops — so a comparison over only its supported materials.
    #[test]
    #[ignore = "needs an NVIDIA GPU with OptiX"]
    fn coat() {
        matches_cpu("openpbr_coat.usda", 128, 96, 512);
    }

    /// Transmission: thick tinted glass (its interior's absorption), rough
    /// dispersive glass, a depth-0 surface tint, and a thin-walled pane that
    /// paths pass or meet and shadow rays see through.
    #[test]
    #[ignore = "needs an NVIDIA GPU with OptiX"]
    fn glass() {
        matches_cpu("glass.usda", 128, 72, 1024);
    }

    /// `UsdPreviewSurface` textures: a UDIM sRGB albedo, an EXR albedo with a
    /// roughness map, a masked metal — filtered by ray cones, as the CPU does.
    #[test]
    #[ignore = "needs an NVIDIA GPU with OptiX"]
    fn textured() {
        matches_cpu("usdpreview_textured.usda", 128, 96, 512);
    }

    /// MaterialX: layered dielectric over Oren-Nayar, a conductor, a mix,
    /// image-driven inputs — the device's program and closure tree.
    #[test]
    #[ignore = "needs an NVIDIA GPU with OptiX"]
    fn materialx_basic() {
        matches_cpu("materialx_basic.usda", 128, 72, 512);
    }

    /// MaterialX surface nodes: open_pbr_surface, standard_surface and
    /// gltf_pbr expanded into their closure trees — less the glTF ruby,
    /// whose volume the device does not render (`tests/scenes`' override).
    #[test]
    #[ignore = "needs an NVIDIA GPU with OptiX"]
    fn materialx_surfaces() {
        matches_cpu("materialx_surfaces_device.usda", 128, 80, 512);
    }

    /// MaterialX EDFs: emission found by bounces alone, at full weight.
    #[test]
    #[ignore = "needs an NVIDIA GPU with OptiX"]
    fn materialx_emissive() {
        matches_cpu("materialx_emissive.usda", 128, 72, 512);
    }

    /// The whole MaterialX surfaces scene, its glTF ruby's Beer-Lambert
    /// volume included: a MaterialX interior that absorbs.
    #[test]
    #[ignore = "needs an NVIDIA GPU with OptiX"]
    fn materialx_volume_absorption() {
        matches_cpu("materialx_surfaces.usda", 128, 80, 512);
    }

    /// MaterialX subsurface and translucent leaves: random walks through
    /// each object's own geometry (jade, skin, marble).
    #[test]
    #[ignore = "needs an NVIDIA GPU with OptiX"]
    fn materialx_subsurface() {
        matches_cpu("materialx_subsurface.usda", 128, 72, 1024);
    }

    /// A rect light: emitter NEE and its bounce-side MIS twin.
    #[test]
    #[ignore = "needs an NVIDIA GPU with OptiX"]
    fn rectlight() {
        matches_cpu("rectlight.usda", 128, 96, 512);
    }

    /// A small bright sun plus an HDRI: distant and dome NEE, both MIS'd.
    #[test]
    #[ignore = "needs an NVIDIA GPU with OptiX"]
    fn domelight() {
        matches_cpu("domelight.usda", 128, 96, 512);
    }
}

/// The instances, each placement's triangles moved into the world and named
/// by its rule, are the world's flattened triangles (`visit_with_normals`),
/// material for material; a prototype is stored once however often placed.
#[test]
fn instances_reassemble_the_flattened_world() {
    use crust_gpu::NO_ID;
    for name in [
        "cornellbox.usda",
        "instancing.usda",
        "nested_instancing.usda",
    ] {
        let scene = Scene::from_usd(&sample(name)).expect(name);
        let flat = crust_gpu::FlatScene::from_scene(&scene);
        let key =
            |p: [Vec3A; 3], m: u32| (p.map(|v| (v * 1e3).round().to_array().map(|x| x as i64)), m);

        let mut want = Vec::new();
        let last = std::cell::Cell::new(None);
        scene.world.visit_with_normals(
            0..u32::MAX,
            crust_core::rt::RayMask::ALL,
            |id, p| {
                if let crust_core::rt::Piece::Triangle(t) = p {
                    last.set(Some((id, t)));
                }
            },
            |_, mask, _| {
                if let Some((id, t)) = last.take()
                    && mask.0 & 0xff != 0
                {
                    want.push(key(t, id));
                }
            },
        );

        let mut got = Vec::new();
        for i in &flat.instances {
            let row = |v: [f32; 3], k: usize| {
                i.xf[k][0] * v[0] + i.xf[k][1] * v[1] + i.xf[k][2] * v[2] + i.xf[k][3]
            };
            for t in &flat.triangles[i.first as usize..(i.first + i.count) as usize] {
                let m = if i.id_offset != NO_ID {
                    i.id_offset + t.material
                } else if i.geom_id != NO_ID {
                    i.geom_id
                } else {
                    t.material
                };
                got.push(key(
                    t.p.map(|v| Vec3A::new(row(v, 0), row(v, 1), row(v, 2))),
                    m,
                ));
            }
        }
        want.sort();
        got.sort();
        eprintln!(
            "{name}: {} stored, {} placed, {} instances; {:?}",
            flat.triangles.len(),
            got.len(),
            flat.instances.len(),
            flat.unsupported
        );
        assert_eq!(got.len(), want.len(), "{name}");
        // On a 1e-3 grid: the two sides round differently (one transform
        // composed, one applied in turn), so a vertex on a grid line may land
        // one cell over — a handful in a scene, never a misplaced instance.
        let missing = got
            .iter()
            .filter(|g| want.binary_search(g).is_err())
            .count();
        assert!(
            missing * 1000 <= want.len(),
            "{name}: {missing} placed triangles not in the flattened world"
        );
        let mats = |v: &[([[i64; 3]; 3], u32)]| {
            let mut m: Vec<u32> = v.iter().map(|x| x.1).collect();
            m.sort_unstable();
            m
        };
        assert_eq!(mats(&got), mats(&want), "{name}: materials");
    }
    // Instancing stores less than it places.
    let flat = crust_gpu::FlatScene::from_scene(
        &Scene::from_usd(&sample("nested_instancing.usda")).unwrap(),
    );
    let placed: u32 = flat.instances.iter().map(|i| i.count).sum();
    assert!(
        flat.triangles.len() * 4 < placed as usize,
        "{} stored, {placed} placed",
        flat.triangles.len()
    );
}
