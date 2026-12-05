//! Console formats the PC names or uses differently (Nova's nvrt-gpu resource.rs `pc_format`, `target_format`).

/// The console numbers its depth formats D32_FLOAT_S8X24 (and its typeless and view forms) 118-120; the PC 45-47.
pub fn pc_format(format: u32) -> u32 {
    match format {
        118 => 45,
        119 => 46,
        120 => 47,
        other => other,
    }
}

/// A format the host GPU renders to or writes as unordered access, for the title's: the console renders to
/// B5G5R5A1 (86) and B4G4R4A4 (115), which NVIDIA refuses, and to R9G9B9E5 (67), which no PC GPU does: RGBA8 (the same
/// channels, every 4-bit level exact, every 5-bit one within 1/510) and RGBA16F stand in.
pub fn target_format(format: u32) -> u32 {
    match pc_format(format) {
        86 | 115 => 28,
        67 => 10,
        other => other,
    }
}

/// The linear format of an sRGB one (D3D12 has no unordered access in sRGB; Nova's `fits`).
pub fn linear(format: u32) -> u32 {
    match format {
        29 => 28,
        91 => 87,
        93 => 88,
        72 => 71,
        75 => 74,
        78 => 77,
        99 => 98,
        other => other,
    }
}

/// The typeless format of a colour or depth format's family (covers all 22 DXGI typeless families).
pub fn typeless_of(format: u32) -> Option<u32> {
    match pc_format(format) {
        1 | 2 | 3 | 4 => Some(1),                 // R32G32B32A32
        5 | 6 | 7 | 8 => Some(5),                 // R32G32B32
        9 | 10 | 11 | 12 | 13 | 14 => Some(9),    // R16G16B16A16
        15 | 16 | 17 | 18 => Some(15),            // R32G32
        19 | 20 | 21 | 22 => Some(19),            // R32G8X24
        23 | 24 | 25 => Some(23),                 // R10G10B10A2
        27 | 28 | 29 | 30 | 31 | 32 => Some(27),  // R8G8B8A8
        33 | 34 | 35 | 36 | 37 | 38 => Some(33),  // R16G16
        39 | 40 | 41 | 42 | 43 => Some(39),       // R32
        44 | 45 | 46 | 47 => Some(44),            // R24G8
        48 | 49 | 50 | 51 | 52 => Some(48),       // R8G8
        53 | 54 | 55 | 56 | 57 | 58 | 59 => Some(53), // R16
        60 | 61 | 62 | 63 | 64 => Some(60),       // R8
        70 | 71 | 72 => Some(70),                 // BC1
        73 | 74 | 75 => Some(73),                 // BC2
        76 | 77 | 78 => Some(76),                 // BC3
        79 | 80 | 81 => Some(79),                 // BC4
        82 | 83 | 84 => Some(82),                 // BC5
        87 | 90 | 91 => Some(90),                 // B8G8R8A8
        88 | 92 | 93 => Some(92),                 // B8G8R8X8
        94 | 95 | 96 => Some(94),                 // BC6H
        97 | 98 | 99 => Some(97),                 // BC7
        _ => None,
    }
}

/// The typed format a view of a typeless texture takes when the title's view names none.
pub fn typed_of(typeless: u32) -> u32 {
    match pc_format(typeless) {
        1 => 2,   // R32G32B32A32_FLOAT
        5 => 6,   // R32G32B32_FLOAT
        9 => 10,  // R16G16B16A16_FLOAT
        15 => 16, // R32G32_FLOAT
        19 => 21, // R32_FLOAT_X8X24_TYPELESS
        23 => 24, // R10G10B10A2_UNORM
        27 => 28, // R8G8B8A8_UNORM
        33 => 34, // R16G16_FLOAT
        39 => 41, // R32_FLOAT
        44 => 46, // R24_UNORM_X8_TYPELESS
        48 => 49, // R8G8_UNORM
        53 => 54, // R16_FLOAT
        60 => 61, // R8_UNORM
        70 => 71, // BC1_UNORM
        73 => 74, // BC2_UNORM
        76 => 77, // BC3_UNORM
        79 => 80, // BC4_UNORM
        82 => 83, // BC5_UNORM
        90 => 87, // B8G8R8A8_UNORM
        92 => 88, // B8G8R8X8_UNORM
        94 => 95, // BC6H_UF16
        97 => 98, // BC7_UNORM
        other => other,
    }
}

/// The typeless format of a depth format's family (so a depth texture can take both a DSV and an SRV on D3D12).
pub fn depth_typeless_of(format: u32) -> Option<u32> {
    match pc_format(format) {
        19 | 20 | 21 | 22 => Some(19), // R32G8X24_TYPELESS
        39 | 40 | 41 => Some(39),      // R32_TYPELESS
        44 | 45 | 46 | 47 => Some(44), // R24G8_TYPELESS
        53 | 55 | 56 => Some(53),      // R16_TYPELESS
        _ => None,
    }
}

/// The SRV format and plane slice (0 depth, 1 stencil) for reading a depth texture as a shader resource.
pub fn depth_srv_of(resource_format: u32, wanted_view_format: u32) -> Option<(u32, u32)> {
    let want = pc_format(wanted_view_format);
    match pc_format(resource_format) {
        19 | 20 => Some(if want == 22 { (22, 1) } else { (21, 0) }), // R32_FLOAT_X8X24 / X32_TYPELESS_G8X24_UINT
        39 | 40 => Some((41, 0)),                                    // R32_FLOAT
        44 | 45 => Some(if want == 47 { (47, 1) } else { (46, 0) }), // R24_UNORM_X8 / X24_TYPELESS_G8_UINT
        53 | 55 => Some((56, 0)),                                    // R16_UNORM
        _ => None,
    }
}

/// The depth format a depth-stencil view takes of a texture in a depth format's family (D3D12 makes no depth view
/// in a typeless or colour format: R32G8X24 typeless (19) and its plane views 21/22 view as D32_FLOAT_S8X24 (20),
/// R32 typeless 39 and R32_FLOAT 41 as D32_FLOAT 40, R24G8 typeless 44 and 46/47 as D24_UNORM_S8 45, R16 typeless 53
/// and R16_UNORM 56 as D16_UNORM 55). The depth formats themselves are kept.
pub fn depth_of(format: u32) -> u32 {
    match format {
        19 | 21 | 22 => 20,
        39 | 41 => 40,
        44 | 46 | 47 => 45,
        53 | 56 => 55,
        other => other,
    }
}

/// Integer formats: D3D12 cannot blend into them (the console ignores blending there; titles leave it on).
pub fn integer(format: u32) -> bool {
    // DXGI: the _UINT and _SINT formats.
    matches!(format, 3 | 4 | 7 | 8 | 12 | 14 | 17 | 18 | 25 | 30 | 32 | 36 | 38 | 42 | 43 | 50 | 52 | 57 | 59 | 62 | 64)
}

#[cfg(test)]
mod tests {
    #[test]
    fn depth_views_name_a_depth_format() {
        assert_eq!(super::depth_of(19), 20);
        assert_eq!(super::depth_of(39), 40);
        assert_eq!(super::depth_of(44), 45);
        assert_eq!(super::depth_of(53), 55);
        assert_eq!(super::depth_of(20), 20);
        assert_eq!(super::depth_of(28), 28);
        assert_eq!(super::depth_typeless_of(20), Some(19));
        assert_eq!(super::depth_typeless_of(40), Some(39));
        assert_eq!(super::depth_typeless_of(45), Some(44));
        assert_eq!(super::depth_typeless_of(55), Some(53));
        assert_eq!(super::depth_srv_of(19, 0), Some((21, 0)));
        assert_eq!(super::depth_srv_of(19, 22), Some((22, 1)));
        assert_eq!(super::depth_srv_of(44, 47), Some((47, 1)));
        assert_eq!(super::depth_srv_of(53, 56), Some((56, 0)));
    }

    use super::*;
    #[test]
    fn stand_ins() {
        assert_eq!(target_format(115), 28);
        assert_eq!(target_format(118), 45);
        assert_eq!(pc_format(28), 28);
        assert!(integer(62) && integer(30) && !integer(63) && !integer(28) && !integer(31));
    }
}
