//! Axis-aligned bounding box for an artefact, and the rigid+scale transform of its extent.
//!
//! Zero-alloc: operates over fixed `[f32; 3]` arrays and SIMD 3-axis `center + |R| * h` bounds —
//! no `Vec`, no heap, suitable for the hot path. Rotation/translation come from the PGA motor
//! oracle (`spatial_math::pga`), matching the GPU projector.

use crate::spatial_math::pga::{blade4_to_quat, sandwich_point, Motor};
use crate::spatial_math::simd::SimdF32x4;

/// An axis-aligned bounding box (model or world space).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Aabb {
    pub min: [f32; 3],
    pub max: [f32; 3],
}

impl Aabb {
    #[inline]
    /// Creates `Aabb` with the given state.
    pub fn new(min: [f32; 3], max: [f32; 3]) -> Self {
        Aabb { min, max }
    }

    /// AABB enclosing a point set; `None` if empty. (No allocation — single pass.)
    pub fn from_points(points: &[[f32; 3]]) -> Option<Aabb> {
        let first = *points.first()?;
        let mut min = first;
        let mut max = first;
        for p in &points[1..] {
            for k in 0..3 {
                if p[k] < min[k] {
                    min[k] = p[k];
                }
                if p[k] > max[k] {
                    max[k] = p[k];
                }
            }
        }
        Some(Aabb { min, max })
    }

    #[inline]
    /// `Aabb::center`.
    pub fn center(&self) -> [f32; 3] {
        [
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
        ]
    }

    /// Per-axis extent (`max - min`).
    #[inline]
    pub fn extent(&self) -> [f32; 3] {
        [
            self.max[0] - self.min[0],
            self.max[1] - self.min[1],
            self.max[2] - self.min[2],
        ]
    }

    /// Enclosed volume (product of extents).
    #[inline]
    pub fn volume(&self) -> f32 {
        let e = self.extent();
        e[0] * e[1] * e[2]
    }

    #[inline]
    /// `Aabb::contains_point`.
    pub fn contains_point(&self, p: [f32; 3]) -> bool {
        (0..3).all(|k| p[k] >= self.min[k] && p[k] <= self.max[k])
    }

    /// Whether `self` fully encloses `other`.
    #[inline]
    pub fn contains(&self, other: &Aabb) -> bool {
        (0..3).all(|k| other.min[k] >= self.min[k] && other.max[k] <= self.max[k])
    }

    /// Transform the box by a per-axis `scale` about its own centre, then a rigid PGA `motor`
    /// (rotation + translation), and return the enclosing AABB of the result. Zero-alloc.
    pub fn transformed(&self, motor: Motor, scale: [f32; 3]) -> Aabb {
        let c = self.center();
        let h_scaled = SimdF32x4([
            (0.5 * (self.max[0] - self.min[0]) * scale[0]).abs(),
            (0.5 * (self.max[1] - self.min[1]) * scale[1]).abs(),
            (0.5 * (self.max[2] - self.min[2]) * scale[2]).abs(),
            0.0,
        ]);

        let new_center = SimdF32x4::from_vec3(sandwich_point(motor, c), 0.0);

        const IDENTITY_EPS: f32 = 1e-6;
        let is_identity_rot = (motor.r[0] - 1.0).abs() <= IDENTITY_EPS
            && motor.r[1].abs() <= IDENTITY_EPS
            && motor.r[2].abs() <= IDENTITY_EPS
            && motor.r[3].abs() <= IDENTITY_EPS
            && motor.d.iter().all(|&x| x.abs() <= IDENTITY_EPS);

        let new_half = if is_identity_rot {
            h_scaled
        } else {
            let [w, x, y, z] = blade4_to_quat(motor.r);
            let col0 = SimdF32x4([
                w * w + x * x - y * y - z * z,
                2.0 * (x * y + w * z),
                2.0 * (x * z - w * y),
                0.0,
            ])
            .abs();
            let col1 = SimdF32x4([
                2.0 * (x * y - w * z),
                w * w - x * x + y * y - z * z,
                2.0 * (y * z + w * x),
                0.0,
            ])
            .abs();
            let col2 = SimdF32x4([
                2.0 * (x * z + w * y),
                2.0 * (y * z - w * x),
                w * w - x * x - y * y + z * z,
                0.0,
            ])
            .abs();

            let e0 = col0.mul(h_scaled.splat_x());
            let e1 = col1.mul_add(h_scaled.splat_y(), e0);
            col2.mul_add(h_scaled.splat_z(), e1)
        };

        Aabb {
            min: new_center.sub(new_half).to_vec3(),
            max: new_center.add(new_half).to_vec3(),
        }
    }

    /// Transform the box by an arbitrary column-major affine matrix `m` using the 3-axis
    /// `center + |R| * h` SIMD formulation (conservative and exact for all affine transforms).
    #[inline]
    pub fn transformed_affine(&self, m: [[f32; 4]; 4]) -> Aabb {
        let c = SimdF32x4([
            0.5 * (self.min[0] + self.max[0]),
            0.5 * (self.min[1] + self.max[1]),
            0.5 * (self.min[2] + self.max[2]),
            0.0,
        ]);
        let h = SimdF32x4([
            0.5 * (self.max[0] - self.min[0]),
            0.5 * (self.max[1] - self.min[1]),
            0.5 * (self.max[2] - self.min[2]),
            0.0,
        ])
        .abs();

        let m0 = SimdF32x4::from_vec3([m[0][0], m[0][1], m[0][2]], 0.0);
        let m1 = SimdF32x4::from_vec3([m[1][0], m[1][1], m[1][2]], 0.0);
        let m2 = SimdF32x4::from_vec3([m[2][0], m[2][1], m[2][2]], 0.0);
        let m3 = SimdF32x4::from_vec3([m[3][0], m[3][1], m[3][2]], 0.0);

        let new_center = m2.mul_add(
            c.splat_z(),
            m1.mul_add(c.splat_y(), m0.mul_add(c.splat_x(), m3)),
        );
        let new_half = m2.abs().mul_add(
            h.splat_z(),
            m1.abs().mul_add(h.splat_y(), m0.abs().mul(h.splat_x())),
        );

        Aabb {
            min: new_center.sub(new_half).to_vec3(),
            max: new_center.add(new_half).to_vec3(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit() -> Aabb {
        Aabb::new([-1.0, -1.0, -1.0], [1.0, 1.0, 1.0])
    }

    #[test]
    fn extent_volume_center() {
        let b = unit();
        assert_eq!(b.extent(), [2.0, 2.0, 2.0]);
        assert_eq!(b.volume(), 8.0);
        assert_eq!(b.center(), [0.0, 0.0, 0.0]);
    }

    #[test]
    fn identity_transform_is_noop() {
        let b = unit();
        let out = b.transformed(Motor::identity(), [1.0, 1.0, 1.0]);
        for k in 0..3 {
            assert!((out.min[k] - b.min[k]).abs() < 1e-5);
            assert!((out.max[k] - b.max[k]).abs() < 1e-5);
        }
    }

    #[test]
    fn scale_shrinks_extent_about_centre() {
        let out = unit().transformed(Motor::identity(), [0.5, 0.5, 0.5]);
        assert!((out.extent()[0] - 1.0).abs() < 1e-5); // 2.0 * 0.5
        assert_eq!(out.center(), [0.0, 0.0, 0.0]); // centre preserved
    }

    #[test]
    fn contains_and_from_points() {
        let b = Aabb::from_points(&[[0.0, 0.0, 0.0], [1.0, 2.0, 3.0], [-1.0, 0.0, 0.0]]).unwrap();
        assert_eq!(b.min, [-1.0, 0.0, 0.0]);
        assert_eq!(b.max, [1.0, 2.0, 3.0]);
        assert!(b.contains_point([0.0, 1.0, 1.0]));
        assert!(!b.contains_point([5.0, 0.0, 0.0]));
        assert!(Aabb::from_points(&[]).is_none());
    }

    fn transformed_8corner_reference(b: &Aabb, motor: Motor, scale: [f32; 3]) -> Aabb {
        let c = b.center();
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for ix in 0..8u8 {
            let corner = [
                if ix & 1 == 0 { b.min[0] } else { b.max[0] },
                if ix & 2 == 0 { b.min[1] } else { b.max[1] },
                if ix & 4 == 0 { b.min[2] } else { b.max[2] },
            ];
            let scaled = [
                c[0] + (corner[0] - c[0]) * scale[0],
                c[1] + (corner[1] - c[1]) * scale[1],
                c[2] + (corner[2] - c[2]) * scale[2],
            ];
            let w = sandwich_point(motor, scaled);
            for k in 0..3 {
                min[k] = min[k].min(w[k]);
                max[k] = max[k].max(w[k]);
            }
        }
        Aabb { min, max }
    }

    fn transformed_affine_8corner_reference(b: &Aabb, m: [[f32; 4]; 4]) -> Aabb {
        let mut min = [f32::INFINITY; 3];
        let mut max = [f32::NEG_INFINITY; 3];
        for ix in 0..8u8 {
            let corner = [
                if ix & 1 == 0 { b.min[0] } else { b.max[0] },
                if ix & 2 == 0 { b.min[1] } else { b.max[1] },
                if ix & 4 == 0 { b.min[2] } else { b.max[2] },
            ];
            let w = [
                m[0][0] * corner[0] + m[1][0] * corner[1] + m[2][0] * corner[2] + m[3][0],
                m[0][1] * corner[0] + m[1][1] * corner[1] + m[2][1] * corner[2] + m[3][1],
                m[0][2] * corner[0] + m[1][2] * corner[1] + m[2][2] * corner[2] + m[3][2],
            ];
            for k in 0..3 {
                min[k] = min[k].min(w[k]);
                max[k] = max[k].max(w[k]);
            }
        }
        Aabb { min, max }
    }

    #[test]
    fn transformed_matches_8corner_reference_across_rotations_and_scales() {
        use crate::spatial_math::pga::{motor_mul, motor_translate, rotor_from_axis_angle};

        let boxes = [
            unit(),
            Aabb::new([1.0, -3.5, 2.0], [4.5, 1.0, 5.25]),
            Aabb::new([-10.0, -0.5, -2.0], [-4.0, 2.5, 0.5]),
        ];
        let motors = [
            Motor::identity(),
            motor_translate([3.5, -2.0, 7.25]),
            Motor::from_rotor(rotor_from_axis_angle([0.0, 1.0, 0.0], 0.785_398_2)),
            motor_mul(
                motor_translate([-5.0, 2.25, 1.5]),
                Motor::from_rotor(rotor_from_axis_angle(
                    [0.577_350_26, 0.577_350_26, 0.577_350_26],
                    1.15,
                )),
            ),
        ];
        let scales = [
            [1.0, 1.0, 1.0],
            [0.5, 2.0, 0.25],
            [-1.5, 0.75, -0.5],
        ];

        for b in boxes {
            for m in motors {
                for s in scales {
                    let fast = b.transformed(m, s);
                    let ref_box = transformed_8corner_reference(&b, m, s);
                    for k in 0..3 {
                        assert!(
                            (fast.min[k] - ref_box.min[k]).abs() < 1e-4,
                            "min[{k}]: fast={} ref={}",
                            fast.min[k],
                            ref_box.min[k]
                        );
                        assert!(
                            (fast.max[k] - ref_box.max[k]).abs() < 1e-4,
                            "max[{k}]: fast={} ref={}",
                            fast.max[k],
                            ref_box.max[k]
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn transformed_affine_matches_8corner_reference() {
        let b = Aabb::new([-1.5, 0.25, -3.0], [2.0, 4.5, 1.0]);
        let m = [
            [1.2, 0.35, -0.5, 0.0],
            [-0.4, 0.8, 0.6, 0.0],
            [0.15, -0.25, 1.9, 0.0],
            [4.0, -7.5, 2.25, 1.0],
        ];
        let fast = b.transformed_affine(m);
        let ref_box = transformed_affine_8corner_reference(&b, m);
        for k in 0..3 {
            assert!((fast.min[k] - ref_box.min[k]).abs() < 1e-5);
            assert!((fast.max[k] - ref_box.max[k]).abs() < 1e-5);
        }
    }
}
