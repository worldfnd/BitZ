//! PCLMULQDQ kernels for `GF(2^128)`.
//!
//! The x86-64 counterpart of the NEON kernel: the portable pipeline with
//! [`super::portable::clmul64`] replaced by one instruction, held in vector
//! registers throughout. PCLMULQDQ picks a lane of each operand by immediate
//! (bit 0 for the first, bit 4 for the second), so no operand swap is needed.
//!
//! The intrinsics below need only `sse2` and `pclmulqdq`; `sse4.1` is in the
//! gate so the compiler can move the high lane with `pextrq`/`pinsrq`. Every
//! intrinsic call is sound because the module compiles only with those features
//! enabled crate-wide.

use core::arch::x86_64::{
    __m128i, _mm_clmulepi64_si128, _mm_loadu_si128, _mm_set_epi64x, _mm_setzero_si128,
    _mm_slli_si128, _mm_srli_si128, _mm_storeu_si128, _mm_xor_si128,
};

use super::REDUCTION;

#[inline(always)]
fn load(w: [u64; 2]) -> __m128i {
    // SAFETY: two initialized words provide all 16 bytes. No SIMD alignment is needed.
    unsafe { _mm_loadu_si128(w.as_ptr().cast()) }
}

#[inline(always)]
fn store(v: __m128i) -> [u64; 2] {
    let mut out = [0u64; 2];
    // SAFETY: out owns 16 writable bytes. The unaligned store covers exactly that array.
    unsafe { _mm_storeu_si128(out.as_mut_ptr().cast(), v) };
    out
}

/// `lower + upper * X^64`, reduced: `upper`'s low word moves up one word, and
/// its high word lands on `X^128 = g`, a product of at most 71 bits.
///
/// The same fold as the NEON kernel's `mul_interleaved`, credited there.
#[inline(always)]
fn fold(lower: __m128i, upper: __m128i) -> __m128i {
    unsafe {
        let g = _mm_set_epi64x(0, REDUCTION as i64);
        let high = _mm_clmulepi64_si128::<0x01>(upper, g);
        _mm_xor_si128(lower, _mm_xor_si128(_mm_slli_si128::<8>(upper), high))
    }
}

/// `low + high * X^128`, reduced by folding `high` down twice: 2 PCLMULQDQ.
#[inline(always)]
fn reduce_256((low, high): Wide) -> __m128i {
    fold(low, fold(unsafe { _mm_setzero_si128() }, high))
}

/// In characteristic 2 the cross terms cancel: 2 PCLMULQDQ before reduction.
#[inline(always)]
fn square_inner(a: __m128i) -> __m128i {
    reduce_256(unsafe {
        (
            _mm_clmulepi64_si128::<0x00>(a, a),
            _mm_clmulepi64_si128::<0x11>(a, a),
        )
    })
}

/// Three polynomial products. Only the low lane of each XOR is consumed.
#[inline(always)]
fn karatsuba(a: __m128i, b: __m128i) -> (__m128i, __m128i, __m128i) {
    use core::arch::x86_64::_mm_shuffle_epi32;
    // SAFETY: this module is only compiled with PCLMULQDQ and SSE4.1.
    unsafe {
        let low = _mm_clmulepi64_si128::<0x00>(a, b);
        let high = _mm_clmulepi64_si128::<0x11>(a, b);
        let ax = _mm_xor_si128(a, _mm_shuffle_epi32::<0x4e>(a));
        let bx = _mm_xor_si128(b, _mm_shuffle_epi32::<0x4e>(b));
        let both = _mm_clmulepi64_si128::<0x00>(ax, bx);
        let cross = _mm_xor_si128(both, _mm_xor_si128(low, high));
        (low, cross, high)
    }
}

#[inline]
pub fn mul(a: [u64; 2], b: [u64; 2]) -> [u64; 2] {
    let (t0, t1, t2) = karatsuba(load(a), load(b));
    store(fold(t0, fold(t1, t2)))
}

#[inline]
pub fn square(a: [u64; 2]) -> [u64; 2] {
    store(square_inner(load(a)))
}

/// `k` squarings with one load and one store.
#[inline]
pub fn square_n(a: [u64; 2], k: u32) -> [u64; 2] {
    let mut v = load(a);
    for _ in 0..k {
        v = square_inner(v);
    }
    store(v)
}

/// An unreduced product has degree at most 254. XOR accumulation cannot
/// raise the degree, so two registers suffice for any number of terms.
pub type Wide = (__m128i, __m128i);

#[inline]
pub fn wide_zero() -> Wide {
    unsafe { (_mm_setzero_si128(), _mm_setzero_si128()) }
}

#[inline]
pub fn wide_of(a: [u64; 2]) -> Wide {
    unsafe { (load(a), _mm_setzero_si128()) }
}

#[inline]
pub fn wide_mul(a: [u64; 2], b: [u64; 2]) -> Wide {
    let (t0, t1, t2) = karatsuba(load(a), load(b));
    unsafe {
        (
            _mm_xor_si128(t0, _mm_slli_si128::<8>(t1)),
            _mm_xor_si128(t2, _mm_srli_si128::<8>(t1)),
        )
    }
}

#[inline]
pub fn wide_add(x: Wide, y: Wide) -> Wide {
    unsafe { (_mm_xor_si128(x.0, y.0), _mm_xor_si128(x.1, y.1)) }
}

#[inline]
pub fn wide_add_low(x: Wide, a: [u64; 2]) -> Wide {
    unsafe { (_mm_xor_si128(x.0, load(a)), x.1) }
}

#[inline]
pub fn wide_reduce(w: Wide) -> [u64; 2] {
    store(reduce_256(w))
}

/// Each entry point against its portable counterpart. The maps are linear (or
/// bilinear) over `F_2`, so the single-bit inputs cover every coefficient.
#[cfg(test)]
mod tests {
    use super::super::portable;
    use super::*;
    use rand_core::{Rng, SeedableRng};
    use rand_pcg::Pcg64;

    fn random<const N: usize>(rng: &mut Pcg64) -> [u64; N] {
        std::array::from_fn(|_| rng.next_u64())
    }

    fn single_bit<const N: usize>(i: usize) -> [u64; N] {
        let mut w = [0; N];
        w[i / 64] = 1 << (i % 64);
        w
    }

    /// Every single-bit element, dense and zero extremes, and random ones.
    fn elements(seed: u64) -> Vec<[u64; 2]> {
        let mut rng = Pcg64::seed_from_u64(seed);
        let mut out: Vec<[u64; 2]> = (0..128).map(single_bit).collect();
        out.extend([[0, 0], [REDUCTION, 0], [u64::MAX, 0], [0, u64::MAX]]);
        out.push([u64::MAX; 2]);
        out.extend((0..64).map(|_| random::<2>(&mut rng)));
        out
    }

    /// Unreduced words, so an error the fold would cancel still shows up.
    fn wide_words(w: Wide) -> [u64; 4] {
        let ([w0, w1], [w2, w3]) = (store(w.0), store(w.1));
        [w0, w1, w2, w3]
    }

    #[test]
    fn pclmul_mul_matches_portable() {
        let elements = elements(301);
        for &a in &elements {
            for &b in &elements {
                assert_eq!(mul(a, b), portable::mul(a, b), "{a:x?} * {b:x?}");
            }
        }
    }

    #[test]
    fn pclmul_wide_mul_matches_portable() {
        let elements = elements(302);
        for &a in &elements {
            for &b in &elements {
                let got = wide_words(wide_mul(a, b));
                assert_eq!(got, portable::wide_mul(a, b), "{a:x?} * {b:x?}");
            }
        }
    }

    #[test]
    fn pclmul_square_matches_portable() {
        for a in elements(303) {
            assert_eq!(square(a), portable::square(a), "{a:x?}");
            for k in [0, 1, 6, 24, 48, 127] {
                assert_eq!(square_n(a, k), portable::square_n(a, k), "{a:x?}, k = {k}");
            }
        }
    }

    /// Over arbitrary 256-bit values, not only those reachable as products.
    #[test]
    fn pclmul_reduce_matches_portable() {
        let mut rng = Pcg64::seed_from_u64(304);
        let mut cases: Vec<[u64; 4]> = (0..256).map(single_bit).collect();
        cases.extend([[0; 4], [u64::MAX; 4]]);
        cases.extend((0..512).map(|_| random::<4>(&mut rng)));
        for r in cases {
            let wide = (load([r[0], r[1]]), load([r[2], r[3]]));
            assert_eq!(wide_reduce(wide), portable::wide_reduce(r), "{r:x?}");
        }
    }

    #[test]
    fn pclmul_accumulator_matches_portable() {
        let mut rng = Pcg64::seed_from_u64(305);
        let (mut got, mut want) = (wide_zero(), portable::wide_zero());
        assert_eq!(wide_words(got), want);
        for _ in 0..512 {
            let [a, b, c]: [[u64; 2]; 3] = std::array::from_fn(|_| random(&mut rng));
            assert_eq!(wide_words(wide_of(c)), portable::wide_of(c));

            got = wide_add(got, wide_mul(a, b));
            want = portable::wide_add(want, portable::wide_mul(a, b));
            assert_eq!(wide_words(got), want);

            got = wide_add_low(got, c);
            want = portable::wide_add_low(want, c);
            assert_eq!(wide_words(got), want);
            assert_eq!(wide_reduce(got), portable::wide_reduce(want));
        }
    }
}
