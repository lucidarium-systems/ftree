#![cfg_attr(not(test), no_std)]
extern crate alloc;
use alloc::vec::Vec;
use core::hint::select_unpredictable;
use core::ops::{AddAssign, SubAssign};

#[cfg(feature = "serde")]
use serde::{Deserialize, Serialize};

#[cfg_attr(feature = "serde", derive(Serialize, Deserialize))]
#[derive(Debug, Clone, PartialEq, Eq, Ord, PartialOrd, Hash)]
pub struct FenwickTree<T> {
    inner: Vec<T>,
}

impl<T> FromIterator<T> for FenwickTree<T>
where
    T: Copy + AddAssign,
{
    /// Creates a new fenwick tree.
    ///
    /// # Examples
    ///
    /// ```
    /// use ftree::FenwickTree;
    ///
    /// let lengths: [usize; 5] = [1, 6, 3, 9, 2];
    /// // This is how lengths fenwick tree will look like internally
    /// let fenwick_tree: Vec<usize> = vec![1, 7, 3, 19, 2];
    /// // And this is how it can be constructed
    /// let initialized_fenwick_tree = FenwickTree::from_iter(lengths);
    /// ```
    fn from_iter<I>(iter: I) -> Self
    where
        I: IntoIterator<Item = T>,
    {
        let mut inner: Vec<T> = iter.into_iter().collect();
        let slice = inner.as_mut_slice();
        let n = slice.len();
        let mut i = 0usize;

        while let Some(block) = i.checked_add(8).and_then(|end| slice.get_mut(i..end)) {
            let mut v1 = block[1];
            v1 += block[0];
            block[1] = v1;

            let mut v3 = block[3];
            v3 += v1;
            v3 += block[2];
            block[3] = v3;

            let mut v5 = block[5];
            v5 += block[4];
            block[5] = v5;

            let mut v7 = block[7];
            v7 += v3;
            v7 += v5;
            v7 += block[6];
            block[7] = v7;

            let parent = (i + 7) | (i + 8);
            if let Some(p) = slice.get_mut(parent) {
                *p += v7;
            }
            i += 8;
        }

        while i < n {
            let child = slice[i];
            let parent = i | (i + 1);
            if let Some(p) = slice.get_mut(parent) {
                *p += child;
            }
            i += 1;
        }

        FenwickTree { inner }
    }
}

impl<const N: usize> From<[usize; N]> for FenwickTree<usize> {
    fn from(value: [usize; N]) -> Self {
        return FenwickTree::from_iter(value.into_iter());
    }
}

impl<T> FenwickTree<T> {
    /// Creates an empty fenwick tree.
    ///
    pub const fn new() -> Self {
        let inner = Vec::new();

        Self { inner }
    }

    pub fn is_empty(&self) -> bool {
        self.inner.is_empty()
    }

    pub fn len(&self) -> usize {
        self.inner.len()
    }
}

impl<T> FenwickTree<T> {
    /// Computes the prefix sum up until the desired index.
    ///
    /// The prefix sum up until the zeroth element is 0, since there is nothing before it.
    ///
    /// The prefix sum up until an index larger than the length is undefined, since every
    /// element after the length - 1 is undefined, therefore it will panic.
    ///
    /// # Examples
    ///
    /// ```
    /// use ftree::FenwickTree;
    ///
    /// let lengths = [1, 6, 3, 9, 2];
    /// let fenwick_array = FenwickTree::from_iter(lengths);
    ///
    /// let cases: Vec<(usize, usize)> =
    ///  vec![(0, 0), (1, 1), (2, 7), (3, 10), (4, 19), (5, 21)];
    ///
    /// cases
    ///   .into_iter()
    ///   .for_each(|(idx, expected_sum)| assert_eq!(fenwick_array.prefix_sum(idx, 0), expected_sum))
    /// ```
    pub fn prefix_sum(&self, index: usize, mut sum: T) -> T
    where
        T: Copy + AddAssign,
    {
        let slice = &self.inner[..index];
        let mut current_idx = index;

        while let Some(&value) = slice.get(current_idx.wrapping_sub(1)) {
            sum += value;
            current_idx &= current_idx - 1;
        }

        sum
    }
    /// Increments a given index with a difference.
    ///
    /// # Examples
    ///
    /// ```
    /// use ftree::FenwickTree;
    ///
    /// let lengths = [1, 6, 3, 9, 2];
    /// let mut fenwick_array = FenwickTree::from_iter(lengths);
    ///
    /// let cases: Vec<(usize, usize)> = vec![(0, 0), (1, 2), (2, 8), (3, 11), (4, 20), (5, 22)];
    ///
    /// fenwick_array.add_at(0, 1);
    ///
    /// cases
    ///   .into_iter()
    ///   .for_each(|(idx, expected_sum)| assert_eq!(fenwick_array.prefix_sum(idx, 0), expected_sum))
    /// ```
    pub fn add_at(&mut self, index: usize, diff: T)
    where
        T: Copy + AddAssign,
    {
        let mut current_idx = index;

        while let Some(value) = self.inner.get_mut(current_idx) {
            *value += diff;
            current_idx |= current_idx + 1;
        }
    }
    /// Appends a new value to the end of the Fenwick tree.
    ///
    /// # Examples
    ///
    /// ```
    /// use ftree::FenwickTree;
    ///
    /// let mut fenwick_array = FenwickTree::from_iter([1, 6, 3].into_iter());
    /// fenwick_array.push(9);
    ///
    /// // Check prefix sums after pushing
    /// assert_eq!(fenwick_array.prefix_sum(1, 0), 1);  // sum of [1]
    /// assert_eq!(fenwick_array.prefix_sum(2, 0), 7);  // sum of [1, 6]
    /// assert_eq!(fenwick_array.prefix_sum(3, 0), 10); // sum of [1, 6, 3]
    /// assert_eq!(fenwick_array.prefix_sum(4, 0), 19); // sum of [1, 6, 3, 9]
    /// ```
    pub fn push(&mut self, mut value: T)
    where
        T: Copy + AddAssign + Default,
    {
        let slice = self.inner.as_slice();
        let index = slice.len();
        let mut step = 1;

        while (index & step) != 0 {
            if let Some(&child) = slice.get(index - step) {
                value += child;
            }
            step <<= 1;
        }

        self.inner.push(value);
    }
    /// Subtracts a difference from a given index.
    ///
    /// # Examples
    ///
    /// ```
    /// use ftree::FenwickTree;
    ///
    /// let lengths = [1, 6, 3, 9, 2];
    /// let mut fenwick_array = FenwickTree::from_iter(lengths);
    ///
    /// let cases: Vec<(usize, usize)> = vec![(0, 0), (1, 0), (2, 6), (3, 9), (4, 18), (5, 20)];
    ///
    /// fenwick_array.sub_at(0, 1);
    ///
    /// cases
    ///   .into_iter()
    ///   .for_each(|(idx, expected_sum)| assert_eq!(fenwick_array.prefix_sum(idx, 0), expected_sum))
    /// ```
    pub fn sub_at(&mut self, index: usize, diff: T)
    where
        T: Copy + SubAssign,
    {
        let mut current_idx = index;

        while let Some(value) = self.inner.get_mut(current_idx) {
            *value -= diff;
            current_idx |= current_idx + 1;
        }
    }
    /// Removes the last element from the Fenwick tree.
    ///
    /// Returns `false` if the tree is empty, and true otherwise.
    ///
    /// # Examples
    ///
    /// ```
    /// use ftree::FenwickTree;
    ///
    /// let mut fenwick_array = FenwickTree::from_iter([1, 6, 3, 9].into_iter());
    ///
    /// assert_eq!(fenwick_array.pop(), true);  
    /// assert_eq!(fenwick_array.prefix_sum(3, 0), 10);  // sum of remaining [1, 6, 3]
    ///
    /// // Can continue popping
    /// assert_eq!(fenwick_array.pop(), true);
    /// assert_eq!(fenwick_array.prefix_sum(2, 0), 7);   // sum of remaining [1, 6]
    ///
    /// // Returns false when empty
    /// fenwick_array.pop();  // removes 6
    /// fenwick_array.pop();  // removes 1
    /// assert_eq!(fenwick_array.pop(), false);
    /// ```
    pub fn pop(&mut self) -> bool
    where
        T: Copy + SubAssign + AddAssign + Default,
    {
        self.inner.pop().is_some()
    }
    /// Given a sum, finds the slot in which in which it would be "contained" within the original
    /// array.
    ///
    /// # Examples
    ///
    /// ```
    /// use ftree::FenwickTree;
    ///
    /// let lengths = [1, 6, 3, 9, 2];
    /// let mut fenwick_array = FenwickTree::from_iter(lengths);
    ///
    /// let cases: Vec<(usize, usize)> = vec![(0, 0), (6, 1), (9, 2), (18, 3), (20, 4)];
    ///
    /// cases
    ///   .into_iter()
    ///   .for_each(|(prefix_sum, idx)| assert_eq!(fenwick_array.index_of(prefix_sum), idx))
    /// ```
    #[inline]
    pub fn index_of(&self, prefix_sum: T) -> usize
    where
        T: Copy + Ord + SubAssign,
    {
        self.index_of_with_remainder(prefix_sum).0
    }
    /// Given a sum, finds the slot in which in which it would be "contained" within the original
    /// array. This method also returns the remainder.
    ///
    /// If the remainder is not needed, use [`Self::index_of()`] instead
    ///
    /// # Examples
    ///
    /// ```
    /// use ftree::FenwickTree;
    ///
    /// let lengths = [1, 6, 3, 9, 2];
    /// let mut fenwick_array = FenwickTree::from_iter(lengths);
    ///
    /// let cases: Vec<(usize, (usize, usize))> = vec![(0, (0, 0)), (6, (1, 5)), (9, (2, 2)), (18, (3, 8)), (20, (4, 1))];
    ///
    /// cases
    ///   .into_iter()
    ///   .for_each(|(prefix_sum, idx)| assert_eq!(fenwick_array.index_of_with_remainder(prefix_sum), idx))
    /// ```
    pub fn index_of_with_remainder(&self, mut prefix_sum: T) -> (usize, T)
    where
        T: Copy + Ord + SubAssign,
    {
        let slice = self.inner.as_slice();
        let mut index = 0;
        let mut bit = most_significant_bit(slice.len());

        while bit != 0 {
            let next = index + bit;
            if let Some(&value) = slice.get(next - 1) {
                let take = value < prefix_sum;
                let mut sub_target = select_unpredictable(take, prefix_sum, value);
                sub_target -= value;
                index = select_unpredictable(take, next, index);
                prefix_sum = select_unpredictable(take, sub_target, prefix_sum);
            }
            bit >>= 1;
        }

        (index, prefix_sum)
    }
}

const fn most_significant_bit(n: usize) -> usize {
    if n == 0 {
        0
    } else {
        1 << (usize::BITS - 1 - n.leading_zeros())
    }
}

#[cfg(test)]
mod tests {
    use super::FenwickTree;
    use alloc::vec;
    use alloc::vec::Vec;

    #[test]
    fn test_new() {
        let lengths: [usize; 5] = [1, 6, 3, 9, 2];
        let expected_index: Vec<usize> = vec![1, 7, 3, 19, 2];
        let actual_index = FenwickTree::from_iter(lengths);
        assert_eq!(expected_index, actual_index.inner)
    }

    #[test]
    fn test_prefix_sum() {
        let lengths = [1, 6, 3, 9, 2];
        let fenwick_array = FenwickTree::from_iter(lengths);

        let cases: Vec<(usize, usize)> = vec![(0, 0), (1, 1), (2, 7), (3, 10), (4, 19), (5, 21)];
        // The prefix sum up until the zeroth element is 0, since there is nothing before it
        // The prefix sum up until an index larger than the length is undefined, since every
        // element after the length - 1 is undefined
        cases.into_iter().for_each(|(idx, expected_sum)| {
            assert_eq!(fenwick_array.prefix_sum(idx, 0), expected_sum)
        })
    }

    #[test]
    fn test_update_index() {
        let lengths = [1, 6, 3, 9, 2];
        let mut fenwick_array = FenwickTree::from_iter(lengths);

        let cases: Vec<(usize, usize)> = vec![(0, 2), (1, 8), (2, 3), (3, 20), (4, 2)];

        fenwick_array.add_at(0, 1);

        cases
            .into_iter()
            .for_each(|(idx, expected_value)| assert_eq!(fenwick_array.inner[idx], expected_value))
    }

    #[test]
    fn test_index_of() {
        let lengths = [1, 6, 3, 9, 2];
        let fenwick_array = FenwickTree::from_iter(lengths);

        let cases: Vec<(usize, usize)> = vec![(0, 0), (6, 1), (9, 2), (18, 3), (20, 4)];

        cases
            .into_iter()
            .for_each(|(prefix_sum, idx)| assert_eq!(fenwick_array.index_of(prefix_sum), idx))
    }

    #[test]
    #[ntest::timeout(1000)]
    fn test_zero_array() {
        // test for a regression where index_of in an array containing only 0 would loop endlessly
        let f0: FenwickTree<usize> = FenwickTree::from([0]);
        assert_eq!(f0.prefix_sum(0, 0), 0);
        assert_eq!(f0.index_of(1), 1);
    }

    #[test]
    fn test_push_empty() {
        let mut fenwick = FenwickTree::new();
        fenwick.push(5);
        assert_eq!(fenwick.inner, vec![5]);
        assert_eq!(fenwick.prefix_sum(1, 0), 5);
    }

    #[test]
    fn test_push_sequence() {
        let mut fenwick = FenwickTree::new();
        let values = [1, 6, 3, 9, 2];
        let expected_sums = vec![(1, 1), (2, 7), (3, 10), (4, 19), (5, 21)];

        for &v in values.iter() {
            fenwick.push(v);
        }

        expected_sums
            .into_iter()
            .for_each(|(idx, expected_sum)| assert_eq!(fenwick.prefix_sum(idx, 0), expected_sum));
    }

    #[test]
    fn test_push_after_initialization() {
        let mut fenwick = FenwickTree::from_iter([1, 6, 3].into_iter());
        fenwick.push(9);
        fenwick.push(2);

        let expected_sums = vec![(1, 1), (2, 7), (3, 10), (4, 19), (5, 21)];
        expected_sums
            .into_iter()
            .for_each(|(idx, expected_sum)| assert_eq!(fenwick.prefix_sum(idx, 0), expected_sum));
    }

    #[test]
    fn test_pop_empty() {
        let mut fenwick: FenwickTree<usize> = FenwickTree::new();
        assert_eq!(fenwick.pop(), false);
    }

    #[test]
    fn test_pop_single() {
        let mut fenwick = FenwickTree::from_iter([5].into_iter());
        assert_eq!(fenwick.pop(), true);
        assert!(fenwick.is_empty());
    }

    #[test]
    fn test_pop_sequence() {
        let mut fenwick = FenwickTree::from_iter([1, 6, 3, 9, 2].into_iter());
        assert_eq!(fenwick.pop(), true);
        assert_eq!(fenwick.pop(), true);
        assert_eq!(fenwick.pop(), true);

        assert_eq!(fenwick.prefix_sum(1, 0), 1);
        assert_eq!(fenwick.prefix_sum(2, 0), 7);
    }

    #[test]
    fn test_push_pop_alternating() {
        let mut fenwick = FenwickTree::new();

        fenwick.push(1);
        fenwick.push(6);
        assert_eq!(fenwick.pop(), true);
        fenwick.push(3);
        assert_eq!(fenwick.pop(), true);
        fenwick.push(9);
        fenwick.push(2);
        assert_eq!(fenwick.pop(), true);

        assert_eq!(fenwick.prefix_sum(1, 0), 1);
        assert_eq!(fenwick.prefix_sum(2, 0), 10);
    }

    #[test]
    fn test_zero_handling() {
        let mut fenwick = FenwickTree::new();
        fenwick.push(0);
        fenwick.push(0);
        assert_eq!(fenwick.pop(), true);
        assert_eq!(fenwick.prefix_sum(1, 0), 0);
    }

    #[test]
    fn test_negative_values() {
        let mut fenwick: FenwickTree<i32> = FenwickTree::new();
        fenwick.push(-1);
        fenwick.push(2);
        fenwick.push(-3);

        assert_eq!(fenwick.pop(), true);
        assert_eq!(fenwick.prefix_sum(2, 0), 1);
    }

    fn naive_prefix_sums(weights: &[u64]) -> Vec<u64> {
        let mut prefix = Vec::with_capacity(weights.len() + 1);
        prefix.push(0);
        let mut acc = 0u64;
        for &w in weights {
            acc += w;
            prefix.push(acc);
        }
        prefix
    }

    fn oracle_index_of_with_remainder(prefix: &[u64], target: u64) -> (usize, u64) {
        let idx = prefix.partition_point(|&s| s < target).saturating_sub(1);
        (idx, target - prefix[idx])
    }

    fn next_rand(state: &mut u64) -> u64 {
        let mut x = *state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        *state = x;
        x
    }

    fn assert_matches_oracle(tree: &FenwickTree<u64>, weights: &[u64], rng: &mut u64) {
        let n = weights.len();
        assert_eq!(tree.len(), n);
        assert_eq!(tree.is_empty(), n == 0);

        let prefix = naive_prefix_sums(weights);
        for (i, &expected) in prefix.iter().enumerate() {
            assert_eq!(tree.prefix_sum(i, 0), expected, "prefix_sum({i}) n={n}");
            assert_eq!(
                tree.prefix_sum(i, 13),
                expected + 13,
                "prefix_sum({i}, 13) n={n}"
            );
        }

        let total = *prefix.last().unwrap();
        let mut targets = vec![
            0,
            1,
            total,
            total.saturating_add(1),
            total.saturating_add(7),
        ];
        for &p in &prefix {
            targets.push(p);
            targets.push(p.saturating_add(1));
            if p > 0 {
                targets.push(p - 1);
            }
        }
        for _ in 0..16 {
            targets.push(next_rand(rng) % (total.saturating_add(5).max(1)));
        }
        for target in targets {
            let expected = oracle_index_of_with_remainder(&prefix, target);
            assert_eq!(
                tree.index_of_with_remainder(target),
                expected,
                "index_of_with_remainder({target}) n={n}"
            );
            assert_eq!(
                tree.index_of(target),
                expected.0,
                "index_of({target}) n={n}"
            );
        }
    }

    #[test]
    fn test_oracle_all_sizes_0_to_257() {
        let mut rng = 0x517cc1b727220a95u64;
        for n in 0..=257 {
            let mut weights = Vec::with_capacity(n);
            for _ in 0..n {
                let r = next_rand(&mut rng);
                let w = if r & 3 == 0 { 0 } else { (r % 17) + 1 };
                weights.push(w);
            }

            let mut tree_from_iter = FenwickTree::from_iter(weights.iter().copied());
            let mut tree_from_push = FenwickTree::new();
            for &w in &weights {
                tree_from_push.push(w);
            }
            assert_eq!(
                tree_from_iter, tree_from_push,
                "from_iter vs push mismatch at n={n}"
            );

            assert_matches_oracle(&tree_from_iter, &weights, &mut rng);

            if n > 0 {
                for step in 0..4 {
                    let idx = (next_rand(&mut rng) as usize) % n;
                    let delta = (next_rand(&mut rng) % 11) + 1;
                    if step % 2 == 0 {
                        tree_from_iter.add_at(idx, delta);
                        weights[idx] += delta;
                    } else if weights[idx] >= delta {
                        tree_from_iter.sub_at(idx, delta);
                        weights[idx] -= delta;
                    } else {
                        let d = weights[idx];
                        tree_from_iter.sub_at(idx, d);
                        weights[idx] = 0;
                    }
                }
                assert_matches_oracle(&tree_from_iter, &weights, &mut rng);
            }

            while !weights.is_empty() {
                assert!(tree_from_iter.pop());
                weights.pop();
                if weights.len() <= 16 || weights.len().is_power_of_two() {
                    let rebuilt = FenwickTree::from_iter(weights.iter().copied());
                    assert_eq!(tree_from_iter, rebuilt);
                    assert_matches_oracle(&tree_from_iter, &weights, &mut rng);
                }
            }
            assert!(!tree_from_iter.pop());
        }
    }

    #[test]
    fn test_power_of_two_boundaries() {
        let mut rng = 0x243f6a8885a308d3u64;
        let sizes = [
            0, 1, 2, 3, 4, 5, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129, 255, 256,
            257, 511, 512, 513, 1023, 1024, 1025,
        ];
        for n in sizes {
            let weights: Vec<u64> = (0..n).map(|_| next_rand(&mut rng) % 50).collect();
            let tree = FenwickTree::from_iter(weights.iter().copied());
            let mut pushed = FenwickTree::new();
            for &w in &weights {
                pushed.push(w);
            }
            assert_eq!(tree, pushed);
            assert_matches_oracle(&tree, &weights, &mut rng);
        }
    }

    #[test]
    fn test_zero_weights_and_sparse() {
        let mut rng = 0x13198a2e03707344u64;
        for n in 0..=65 {
            let zeros = vec![0u64; n];
            let tree = FenwickTree::from_iter(zeros.iter().copied());
            assert_eq!(tree.index_of_with_remainder(0), (0, 0));
            assert_eq!(tree.index_of_with_remainder(1), (n, 1));
            assert_eq!(tree.index_of_with_remainder(u64::MAX), (n, u64::MAX));
            assert_eq!(tree.index_of(1), n);

            if n > 0 {
                for pos in [0, n / 2, n - 1] {
                    let mut sparse = vec![0u64; n];
                    sparse[pos] = 42;
                    let sparse_tree = FenwickTree::from_iter(sparse.iter().copied());
                    assert_matches_oracle(&sparse_tree, &sparse, &mut rng);
                }
            }
        }
    }

    #[test]
    fn test_large_weights_and_signed_extremes() {
        let mut rng = 0xa4093822299f31d0u64;
        let base = 1u64 << 48;
        let weights: Vec<u64> = (0..130)
            .map(|i| {
                if i % 5 == 0 {
                    0
                } else {
                    base + (next_rand(&mut rng) % 10_000)
                }
            })
            .collect();
        let tree = FenwickTree::from_iter(weights.iter().copied());
        let mut pushed = FenwickTree::new();
        for &w in &weights {
            pushed.push(w);
        }
        assert_eq!(tree, pushed);
        assert_matches_oracle(&tree, &weights, &mut rng);

        // Verify signed i64 extremes do not overflow on value - value in index_of_with_remainder.
        let signed = FenwickTree::from_iter([i64::MIN, 0, 10]);
        assert_eq!(signed.index_of_with_remainder(i64::MIN), (0, i64::MIN));
        assert_eq!(signed.prefix_sum(3, 0), i64::MIN + 10);
    }

    #[test]
    #[should_panic]
    fn test_prefix_sum_out_of_bounds_panics() {
        let tree = FenwickTree::from_iter([1usize, 2, 3]);
        let _ = tree.prefix_sum(4, 0);
    }
}
