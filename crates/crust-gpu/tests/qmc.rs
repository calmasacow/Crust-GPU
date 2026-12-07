//! The device's Sobol sampler (`device/qmc.h`) is openqmc-rs's, bit for bit:
//! every draw the GPU integrator takes is the draw the CPU takes for the same
//! pixel, frame, sample and domain path.
#![cfg(feature = "optix")]
use openqmc::{Sampler, SobolSampler};

#[test]
fn device_sobol_matches_openqmc() {
    let mut checked = 0;
    let paths: [&[i32]; 6] = [
        &[],
        &[0],
        &[1, 3, 2],
        &[1, 0, 5],
        &[7, 11, 13, 4096],
        &[-3, 1 << 20],
    ];
    for (x, y) in [(0, 0), (5, 7), (255, 255), (256, 3), (1919, 1079)] {
        for frame in [0, 1, 42] {
            for sample in [0, 1, 2, 31, 65535, 65536, 200_000] {
                for keys in paths {
                    let mut s: SobolSampler = Sampler::new(x, y, frame, sample);
                    for &k in keys {
                        s = s.new_domain(k);
                    }
                    let (draw, rnd) = crust_gpu::optix::qmc_probe(x, y, frame, sample, keys);
                    checked += 1;
                    assert_eq!(
                        draw,
                        s.draw_sample::<4>(),
                        "draw at ({x},{y}) f{frame} s{sample} {keys:?}"
                    );
                    assert_eq!(
                        rnd,
                        s.draw_rnd::<1>()[0],
                        "rnd at ({x},{y}) f{frame} s{sample} {keys:?}"
                    );
                }
            }
        }
    }
    assert_eq!(checked, 5 * 3 * 7 * 6);
}
