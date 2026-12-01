//! Texture states as VIctory's victory-gpu host.rs keeps them (`HostList::transition` and the submission's prelude):
//! a list notes the state each texture must be in at its first use and records barriers only between its own uses;
//! at submission a short prelude list brings every texture from the state it is really in (the last list that ran
//! left it there) to the one the list starts with. No list puts a texture back in COMMON, and no barrier names a
//! state the texture is not in (one with a wrong before state hangs the GPU, with no word from the debug layer).

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};
use std::sync::Mutex;

use windows::Win32::Graphics::Direct3D12::*;
use windows::core::Interface;

use crate::present::transition;

/// Fast non-cryptographic hasher (FxHash-style) for integer keys (`usize`, `u32`, `(u32, u32)`) in hot paths.
#[derive(Default)]
pub(crate) struct FastHasher(u64);

impl Hasher for FastHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline]
    fn write(&mut self, bytes: &[u8]) {
        let mut h = self.0;
        let mut chunks = bytes.chunks_exact(8);
        for c in &mut chunks {
            let w = u64::from_ne_bytes(c.try_into().unwrap());
            h = (h.rotate_left(5) ^ w).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        for &b in chunks.remainder() {
            h = (h.rotate_left(5) ^ u64::from(b)).wrapping_mul(0x517c_c1b7_2722_0a95);
        }
        self.0 = h;
    }
    #[inline]
    fn write_u32(&mut self, i: u32) {
        self.0 = (self.0.rotate_left(5) ^ u64::from(i)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_u64(&mut self, i: u64) {
        self.0 = (self.0.rotate_left(5) ^ i).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
    #[inline]
    fn write_usize(&mut self, i: usize) {
        self.0 = (self.0.rotate_left(5) ^ (i as u64)).wrapping_mul(0x517c_c1b7_2722_0a95);
    }
}

pub(crate) type FastMap<K, V> = HashMap<K, V, BuildHasherDefault<FastHasher>>;
pub(crate) type FastSet<K> = std::collections::HashSet<K, BuildHasherDefault<FastHasher>>;

/// One list's textures: the state each must be in when the list starts, the one it leaves them in,
/// plus a small scratch buffer for batching `ResourceBarrier` calls per draw/dispatch.
#[derive(Default)]
pub struct ListStates {
    map: FastMap<usize, (D3D12_RESOURCE_STATES, D3D12_RESOURCE_STATES, ID3D12Resource)>,
    pending: Vec<D3D12_RESOURCE_BARRIER>,
}

impl ListStates {
    /// `t` is to be in `wanted` from here on in `list`: a barrier if the list already used it in another state.
    pub fn want(&mut self, list: &ID3D12GraphicsCommandList, t: &ID3D12Resource, wanted: D3D12_RESOURCE_STATES) {
        let key = t.as_raw() as usize;
        // NOVA_LITWATCH (draw/litwatch.rs): the lit target put in a state (first use in the list, or a change).
        if crate::draw::litwatch::on() && self.map.get(&key).is_none_or(|e| e.1 != wanted) {
            crate::draw::litwatch::touch(list, t, || format!("state {:#x}", wanted.0));
        }
        match self.map.get_mut(&key) {
            None => {
                self.map.insert(key, (wanted, wanted, t.clone()));
            }
            Some(e) if e.1 != wanted => {
                // SAFETY: an open list; the texture is in e.1 there.
                unsafe { list.ResourceBarrier(&[transition(t, e.1, wanted)]) };
                e.1 = wanted;
            }
            Some(_) => {}
        }
    }

    /// Batched variant of [`Self::want`]: queues any needed transition into `pending` so callers can submit all
    /// barriers for a draw/dispatch in a single `ResourceBarrier` COM call via [`Self::flush`].
    pub fn want_batched(&mut self, list: &ID3D12GraphicsCommandList, t: &ID3D12Resource, wanted: D3D12_RESOURCE_STATES) {
        let key = t.as_raw() as usize;
        if crate::draw::litwatch::on() && self.map.get(&key).is_none_or(|e| e.1 != wanted) {
            self.flush(list);
            crate::draw::litwatch::touch(list, t, || format!("state {:#x}", wanted.0));
        }
        match self.map.get_mut(&key) {
            None => {
                self.map.insert(key, (wanted, wanted, t.clone()));
            }
            Some(e) if e.1 != wanted => {
                self.pending.push(transition(t, e.1, wanted));
                e.1 = wanted;
            }
            Some(_) => {}
        }
    }

    /// Submits all queued barriers in one `ResourceBarrier` call.
    #[inline]
    pub fn flush(&mut self, list: &ID3D12GraphicsCommandList) {
        if !self.pending.is_empty() {
            // SAFETY: an open list; all queued `ID3D12Resource`s are kept alive in `self.map`.
            unsafe { list.ResourceBarrier(&self.pending) };
            self.pending.clear();
        }
    }

    /// The state `t` is in at this point of the list, if the list used it.
    pub fn current(&self, t: &ID3D12Resource) -> Option<D3D12_RESOURCE_STATES> {
        self.map.get(&(t.as_raw() as usize)).map(|e| e.1)
    }

    pub fn clear(&mut self) {
        self.pending.clear();
        self.map.clear();
    }

    /// Empties the list's record, handing back its textures (kept alive until the GPU ran the list).
    pub fn take_textures(&mut self) -> Vec<ID3D12Resource> {
        self.pending.clear();
        self.map.drain().map(|(_, (_, _, t))| t).collect()
    }

    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

/// The state every texture a submission used is in after it (from the last list that used it).
static NOW: Mutex<Option<FastMap<usize, (D3D12_RESOURCE_STATES, ID3D12Resource)>>> = Mutex::new(None);

/// The barriers that bring `states`' textures to where the list starts, and the states it leaves; called in
/// submission order, under the queue's lock.
pub fn prelude(states: &ListStates) -> Vec<D3D12_RESOURCE_BARRIER> {
    let mut now = NOW.lock().unwrap_or_else(|e| e.into_inner());
    let now = now.get_or_insert_with(FastMap::default);
    let mut barriers = Vec::new();
    for (&key, (first, last, t)) in &states.map {
        if let Some(e) = now.get_mut(&key) {
            if e.0 != *first {
                barriers.push(transition(t, e.0, *first));
            }
            e.0 = *last;
        } else {
            if *first != D3D12_RESOURCE_STATE_COMMON {
                barriers.push(transition(t, D3D12_RESOURCE_STATE_COMMON, *first));
            }
            now.insert(key, (*last, t.clone()));
        }
    }
    barriers
}

/// The title let a texture go: its state is no longer kept (a texture made later at the same address starts in
/// COMMON).
pub fn forget(t: &ID3D12Resource) {
    if let Some(now) = NOW.lock().unwrap_or_else(|e| e.into_inner()).as_mut() {
        now.remove(&(t.as_raw() as usize));
    }
}
