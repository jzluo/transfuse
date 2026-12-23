//! The functions in blood_side.blood, written with PyO3. Like transfuse, each one releases the GIL
//! and reads arrays through the buffer protocol.

use pyo3::buffer::PyBuffer;
use pyo3::prelude::*;

#[pymodule]
mod rust_side {
    use super::*;

    #[pyfunction]
    fn add(py: Python<'_>, a: i64, b: i64) -> i64 {
        py.detach(|| a + b)
    }

    #[pyfunction]
    fn total(py: Python<'_>, xs: PyBuffer<f64>) -> f64 {
        let xs = unsafe { std::slice::from_raw_parts(xs.buf_ptr() as *const f64, xs.item_count()) };
        py.detach(|| {
            let mut sum = 0.0;
            for x in xs {
                sum += x;
            }
            sum
        })
    }

    #[pyfunction]
    fn scale(py: Python<'_>, xs: PyBuffer<f64>, by: f64) {
        let xs = unsafe { std::slice::from_raw_parts_mut(xs.buf_ptr() as *mut f64, xs.item_count()) };
        py.detach(|| {
            for x in xs {
                *x *= by;
            }
        })
    }

    #[pyfunction]
    fn upper(py: Python<'_>, s: &str) -> String {
        py.detach(|| s.to_ascii_uppercase())
    }

    #[pyfunction]
    fn squares(py: Python<'_>, n: u64) -> Vec<u64> {
        py.detach(|| (0..n).map(|i| i * i).collect())
    }

    #[pyfunction]
    fn mandelbrot(py: Python<'_>, width: u64, height: u64, limit: u32) -> u64 {
        py.detach(|| {
            let mut inside = 0;
            for row in 0..height {
                for col in 0..width {
                    let cr = col as f64 / width as f64 * 3.0 - 2.0;
                    let ci = row as f64 / height as f64 * 2.0 - 1.0;
                    let (mut zr, mut zi, mut i) = (0.0, 0.0, 0);
                    while i < limit && zr * zr + zi * zi <= 4.0 {
                        let next = zr * zr - zi * zi + cr;
                        zi = 2.0 * zr * zi + ci;
                        zr = next;
                        i += 1;
                    }
                    if i == limit {
                        inside += 1;
                    }
                }
            }
            inside
        })
    }
}
