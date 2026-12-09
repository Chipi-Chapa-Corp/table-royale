use std::collections::HashMap;

use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Copy, Clone, Debug, Pod, Zeroable)]
pub struct Vertex {
    pub position: [f32; 3],
    pub normal: [f32; 3],
    pub uv: [f32; 2],
}

pub struct TextureData {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

pub struct PartMeshCpu {
    pub vertices: Vec<Vertex>,
    pub indices: Vec<u32>,
    pub base_color: [f32; 4],
    pub roughness: f32,
    pub metallic: f32,
    pub texture_idx: Option<usize>,
}

pub struct FighterModelCpu {
    pub parts: HashMap<String, Vec<PartMeshCpu>>,
    pub textures: Vec<TextureData>,
}

pub fn load_glb_fighter(bytes: &[u8]) -> FighterModelCpu {
    let (doc, buffers, images) = gltf::import_slice(bytes).expect("valid embedded fighter glb");

    let textures: Vec<TextureData> = images
        .into_iter()
        .map(|img| {
            let rgba = match img.format {
                gltf::image::Format::R8G8B8A8 => img.pixels,
                gltf::image::Format::R8G8B8 => {
                    let mut out = Vec::with_capacity((img.width * img.height * 4) as usize);
                    for px in img.pixels.chunks_exact(3) {
                        out.extend_from_slice(&[px[0], px[1], px[2], 255]);
                    }
                    out
                }
                gltf::image::Format::R8 => {
                    let mut out = Vec::with_capacity((img.width * img.height * 4) as usize);
                    for &g in &img.pixels {
                        out.extend_from_slice(&[g, g, g, 255]);
                    }
                    out
                }
                gltf::image::Format::R8G8 => {
                    let mut out = Vec::with_capacity((img.width * img.height * 4) as usize);
                    for px in img.pixels.chunks_exact(2) {
                        out.extend_from_slice(&[px[0], px[1], 255, 255]);
                    }
                    out
                }
                _ => vec![200u8; (img.width * img.height * 4) as usize],
            };
            TextureData {
                width: img.width,
                height: img.height,
                rgba,
            }
        })
        .collect();

    let mut parts: HashMap<String, Vec<PartMeshCpu>> = HashMap::new();
    for node in doc.nodes() {
        let Some(mesh) = node.mesh() else {
            continue;
        };
        let part_name = node
            .name()
            .or_else(|| mesh.name())
            .unwrap_or("part")
            .to_string();

        let mut submeshes = Vec::new();
        for prim in mesh.primitives() {
            let mat = prim.material();
            let pbr = mat.pbr_metallic_roughness();
            let mut base_color = pbr.base_color_factor();
            let texture_idx = pbr
                .base_color_texture()
                .map(|info| info.texture().source().index());
            let mut roughness = pbr.roughness_factor().clamp(0.12, 0.92);
            let mut metallic = pbr.metallic_factor().clamp(0.0, 0.85);

            if texture_idx.is_none() && base_color[3] < 0.7 {
                base_color = [0.22, 0.25, 0.29, 1.0];
                roughness = 0.14;
                metallic = 0.38;
            }

            let reader = prim.reader(|buf| Some(&buffers[buf.index()]));
            let Some(pos_iter) = reader.read_positions() else {
                continue;
            };
            let positions: Vec<[f32; 3]> = pos_iter.collect();
            let normals: Vec<[f32; 3]> = reader
                .read_normals()
                .map(|it| it.collect())
                .unwrap_or_else(|| vec![[0.0, 1.0, 0.0]; positions.len()]);
            let uvs: Vec<[f32; 2]> = reader
                .read_tex_coords(0)
                .map(|tc| tc.into_f32().collect())
                .unwrap_or_else(|| vec![[0.0, 0.0]; positions.len()]);

            let mut vertices = Vec::with_capacity(positions.len());
            for i in 0..positions.len() {
                vertices.push(Vertex {
                    position: positions[i],
                    normal: normals.get(i).copied().unwrap_or([0.0, 1.0, 0.0]),
                    uv: uvs.get(i).copied().unwrap_or([0.0, 0.0]),
                });
            }

            let indices: Vec<u32> = if let Some(idx_reader) = reader.read_indices() {
                idx_reader.into_u32().collect()
            } else {
                (0..positions.len() as u32).collect()
            };

            // Fix smooth-shaded 90° cabinet/table corners: split vertex normals when face angle > 35°
            let mut clean_verts = Vec::with_capacity(indices.len());
            let mut clean_indices = Vec::with_capacity(indices.len());
            for tri in indices.chunks_exact(3) {
                let (i0, i1, i2) = (tri[0] as usize, tri[1] as usize, tri[2] as usize);
                if i0 >= vertices.len() || i1 >= vertices.len() || i2 >= vertices.len() {
                    continue;
                }
                let p0 = glam::Vec3::from_array(vertices[i0].position);
                let p1 = glam::Vec3::from_array(vertices[i1].position);
                let p2 = glam::Vec3::from_array(vertices[i2].position);
                let face_n = (p1 - p0).cross(p2 - p0).normalize_or_zero();
                let base = clean_verts.len() as u32;
                for &vi in &[i0, i1, i2] {
                    let mut v = vertices[vi];
                    let vn = glam::Vec3::from_array(v.normal).normalize_or_zero();
                    if face_n.length_squared() > 0.5 && (vn.length_squared() < 0.5 || face_n.dot(vn) < 0.82) {
                        v.normal = face_n.to_array();
                    }
                    clean_verts.push(v);
                }
                clean_indices.extend_from_slice(&[base, base + 1, base + 2]);
            }

            if !clean_verts.is_empty() && !clean_indices.is_empty() {
                submeshes.push(PartMeshCpu {
                    vertices: clean_verts,
                    indices: clean_indices,
                    base_color,
                    roughness,
                    metallic,
                    texture_idx,
                });
            }
        }

        if !submeshes.is_empty() {
            parts.insert(part_name, submeshes);
        }
    }

    FighterModelCpu { parts, textures }
}

pub fn build_unit_box_mesh() -> (Vec<Vertex>, Vec<u32>) {
    let faces: [([f32; 3], [[f32; 3]; 4]); 6] = [
        ([0.0, 0.0, 1.0], [[-1.0, -1.0, 1.0], [1.0, -1.0, 1.0], [1.0, 1.0, 1.0], [-1.0, 1.0, 1.0]]),
        ([0.0, 0.0, -1.0], [[1.0, -1.0, -1.0], [-1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [1.0, 1.0, -1.0]]),
        ([1.0, 0.0, 0.0], [[1.0, -1.0, 1.0], [1.0, -1.0, -1.0], [1.0, 1.0, -1.0], [1.0, 1.0, 1.0]]),
        ([-1.0, 0.0, 0.0], [[-1.0, -1.0, -1.0], [-1.0, -1.0, 1.0], [-1.0, 1.0, 1.0], [-1.0, 1.0, -1.0]]),
        ([0.0, 1.0, 0.0], [[-1.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, -1.0], [-1.0, 1.0, -1.0]]),
        ([0.0, -1.0, 0.0], [[-1.0, -1.0, -1.0], [1.0, -1.0, -1.0], [1.0, -1.0, 1.0], [-1.0, -1.0, 1.0]]),
    ];
    let uvs = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]];
    let mut verts = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    for (n, corners) in faces {
        let base = verts.len() as u32;
        for (i, p) in corners.iter().enumerate() {
            verts.push(Vertex {
                position: *p,
                normal: n,
                uv: uvs[i],
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (verts, indices)
}

pub fn build_cylinder_mesh(segments: usize, radius: f32, half_height: f32) -> (Vec<Vertex>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut indices = Vec::new();

    // Top cap
    let top_center = verts.len() as u32;
    verts.push(Vertex {
        position: [0.0, half_height, 0.0],
        normal: [0.0, 1.0, 0.0],
        uv: [0.5, 0.5],
    });
    for i in 0..=segments {
        let a = (i as f32 / segments as f32) * std::f32::consts::TAU;
        verts.push(Vertex {
            position: [a.cos() * radius, half_height, a.sin() * radius],
            normal: [0.0, 1.0, 0.0],
            uv: [0.5 + 0.5 * a.cos(), 0.5 + 0.5 * a.sin()],
        });
    }
    for i in 0..segments as u32 {
        indices.extend_from_slice(&[top_center, top_center + 2 + i, top_center + 1 + i]);
    }

    // Bottom cap
    let bot_center = verts.len() as u32;
    verts.push(Vertex {
        position: [0.0, -half_height, 0.0],
        normal: [0.0, -1.0, 0.0],
        uv: [0.5, 0.5],
    });
    for i in 0..=segments {
        let a = (i as f32 / segments as f32) * std::f32::consts::TAU;
        verts.push(Vertex {
            position: [a.cos() * radius, -half_height, a.sin() * radius],
            normal: [0.0, -1.0, 0.0],
            uv: [0.5 + 0.5 * a.cos(), 0.5 + 0.5 * a.sin()],
        });
    }
    for i in 0..segments as u32 {
        indices.extend_from_slice(&[bot_center, bot_center + 1 + i, bot_center + 2 + i]);
    }

    // Side wall
    let side_base = verts.len() as u32;
    for i in 0..=segments {
        let u = i as f32 / segments as f32;
        let a = u * std::f32::consts::TAU;
        let nx = a.cos();
        let nz = a.sin();
        verts.push(Vertex {
            position: [nx * radius, half_height, nz * radius],
            normal: [nx, 0.0, nz],
            uv: [u, 1.0],
        });
        verts.push(Vertex {
            position: [nx * radius, -half_height, nz * radius],
            normal: [nx, 0.0, nz],
            uv: [u, 0.0],
        });
    }
    for i in 0..segments as u32 {
        let k = side_base + i * 2;
        indices.extend_from_slice(&[k, k + 2, k + 1, k + 1, k + 2, k + 3]);
    }

    (verts, indices)
}

fn push_arc_band(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    r_in: f32,
    r_out: f32,
    y_bot: f32,
    y_top: f32,
    a_start: f32,
    a_end: f32,
    segs: usize,
) {
    let mut push_quad = |p0: [f32; 3], p1: [f32; 3], p2: [f32; 3], p3: [f32; 3], n: [f32; 3], u0: f32, u1: f32, v0: f32, v1: f32| {
        let base = verts.len() as u32;
        verts.push(Vertex { position: p0, normal: n, uv: [u0, v0] });
        verts.push(Vertex { position: p1, normal: n, uv: [u1, v0] });
        verts.push(Vertex { position: p2, normal: n, uv: [u1, v1] });
        verts.push(Vertex { position: p3, normal: n, uv: [u0, v1] });
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    };

    let arc_len = (a_end - a_start).abs() * r_out * 2.4;
    let h_span = (y_top - y_bot).abs() * 2.4;
    for i in 0..segs {
        let t0 = i as f32 / segs as f32;
        let t1 = (i + 1) as f32 / segs as f32;
        let u0 = t0 * arc_len;
        let u1 = t1 * arc_len;
        let a0 = a_start + (a_end - a_start) * t0;
        let a1 = a_start + (a_end - a_start) * t1;
        let (c0, s0) = (a0.cos(), a0.sin());
        let (c1, s1) = (a1.cos(), a1.sin());
        let am = 0.5 * (a0 + a1);
        let (cm, sm) = (am.cos(), am.sin());

        let i0b = [c0 * r_in, y_bot, s0 * r_in];
        let i1b = [c1 * r_in, y_bot, s1 * r_in];
        let i0t = [c0 * r_in, y_top, s0 * r_in];
        let i1t = [c1 * r_in, y_top, s1 * r_in];
        let o0b = [c0 * r_out, y_bot, s0 * r_out];
        let o1b = [c1 * r_out, y_bot, s1 * r_out];
        let o0t = [c0 * r_out, y_top, s0 * r_out];
        let o1t = [c1 * r_out, y_top, s1 * r_out];

        push_quad(i0t, o0t, o1t, i1t, [0.0, 1.0, 0.0], u0, u1, 0.0, 0.35);
        push_quad(i0b, i1b, o1b, o0b, [0.0, -1.0, 0.0], u0, u1, 0.0, 0.35);
        push_quad(o0b, o1b, o1t, o0t, [cm, 0.0, sm], u0, u1, 0.0, h_span);
        push_quad(i1b, i0b, i0t, i1t, [-cm, 0.0, -sm], u0, u1, 0.0, h_span);
    }

    for &(ang, sign) in &[(a_start, -1.0f32), (a_end, 1.0f32)] {
        let (c, s) = (ang.cos(), ang.sin());
        let n = [-s * sign, 0.0, c * sign];
        let ib = [c * r_in, y_bot, s * r_in];
        let ob = [c * r_out, y_bot, s * r_out];
        let ot = [c * r_out, y_top, s * r_out];
        let it = [c * r_in, y_top, s * r_in];
        if sign > 0.0 {
            push_quad(ib, ob, ot, it, n, 0.0, 0.35, 0.0, h_span);
        } else {
            push_quad(ob, ib, it, ot, n, 0.0, 0.35, 0.0, h_span);
        }
    }
}

pub fn build_curved_barrier_mesh(r_inner: f32, r_outer: f32, half_angle: f32, segs: usize) -> (Vec<Vertex>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    let r_mid = 0.5 * (r_inner + r_outer);

    // 1. Sleek low curved dark steel plinth bolted flush onto the ring perimeter
    push_arc_band(&mut verts, &mut indices, r_inner, r_outer, -0.02, 0.14, -half_angle, half_angle, segs);
    // 2. Sculpted mid horizontal curved rail
    push_arc_band(&mut verts, &mut indices, r_mid - 0.032, r_mid + 0.032, 0.24, 0.30, -half_angle, half_angle, segs);
    // 3. Sculpted top curved handrail (slightly wider architectural cap)
    push_arc_band(&mut verts, &mut indices, r_mid - 0.044, r_mid + 0.044, 0.38, 0.44, -half_angle, half_angle, segs);

    // 4. 5 slim architectural stanchion posts seated cleanly inside the curved plinth
    for k in 0..5 {
        let frac = k as f32 / 4.0;
        let ang = -half_angle * 0.92 + (half_angle * 1.84) * frac;
        let da = 0.015;
        push_arc_band(
            &mut verts,
            &mut indices,
            r_mid - 0.036,
            r_mid + 0.036,
            0.13,
            0.43,
            ang - da,
            ang + da,
            2,
        );
    }

    (verts, indices)
}

pub fn build_ring_annulus_mesh(r_in: f32, r_out: f32, y_bot: f32, y_top: f32, segs: usize) -> (Vec<Vertex>, Vec<u32>) {
    let mut verts = Vec::new();
    let mut indices = Vec::new();
    push_arc_band(&mut verts, &mut indices, r_in, r_out, y_bot, y_top, 0.0, std::f32::consts::TAU, segs);
    (verts, indices)
}

pub fn build_flat_quad_mesh() -> (Vec<Vertex>, Vec<u32>) {
    let verts = vec![
        Vertex { position: [-1.0, 0.0, -1.0], normal: [0.0, 1.0, 0.0], uv: [-1.0, -1.0] },
        Vertex { position: [1.0, 0.0, -1.0], normal: [0.0, 1.0, 0.0], uv: [1.0, -1.0] },
        Vertex { position: [1.0, 0.0, 1.0], normal: [0.0, 1.0, 0.0], uv: [1.0, 1.0] },
        Vertex { position: [-1.0, 0.0, 1.0], normal: [0.0, 1.0, 0.0], uv: [-1.0, 1.0] },
    ];
    let indices = vec![0, 2, 1, 0, 3, 2];
    (verts, indices)
}

pub fn build_billboard_quad_mesh() -> (Vec<Vertex>, Vec<u32>) {
    let verts = vec![
        Vertex { position: [-1.0, -1.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [-1.0, -1.0] },
        Vertex { position: [1.0, -1.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [1.0, -1.0] },
        Vertex { position: [1.0, 1.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [1.0, 1.0] },
        Vertex { position: [-1.0, 1.0, 0.0], normal: [0.0, 0.0, 1.0], uv: [-1.0, 1.0] },
    ];
    let indices = vec![0, 1, 2, 0, 2, 3];
    (verts, indices)
}

pub fn build_shard_mesh() -> (Vec<Vertex>, Vec<u32>) {
    let pts: [[f32; 3]; 8] = [
        [-1.05, -0.35, -0.25],
        [1.20, -0.10, -0.08],
        [0.45, -0.45, 0.62],
        [-0.75, -0.28, 0.48],
        [-0.88, 0.42, -0.32],
        [0.92, 0.16, 0.04],
        [0.30, 0.35, 0.55],
        [-0.65, 0.50, 0.36],
    ];
    let tris: [[usize; 3]; 12] = [
        [0, 2, 1], [0, 3, 2],
        [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4],
        [1, 2, 6], [1, 6, 5],
        [2, 3, 7], [2, 7, 6],
        [3, 0, 4], [3, 4, 7],
    ];
    let mut verts = Vec::with_capacity(36);
    let mut indices = Vec::with_capacity(36);
    for (ti, tri) in tris.iter().enumerate() {
        let a = glam::Vec3::from_array(pts[tri[0]]);
        let b = glam::Vec3::from_array(pts[tri[1]]);
        let c = glam::Vec3::from_array(pts[tri[2]]);
        let n = (b - a).cross(c - a).normalize_or_zero().to_array();
        let base = verts.len() as u32;
        let u = (ti as f32) * 0.08;
        verts.push(Vertex { position: pts[tri[0]], normal: n, uv: [u, 0.0] });
        verts.push(Vertex { position: pts[tri[1]], normal: n, uv: [u + 0.5, 0.2] });
        verts.push(Vertex { position: pts[tri[2]], normal: n, uv: [u + 0.2, 0.8] });
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    (verts, indices)
}

fn push_tapered_prism(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    center: glam::Vec3,
    rx_bot: f32,
    rz_bot: f32,
    rx_top: f32,
    rz_top: f32,
    half_h: f32,
    yaw: f32,
    phase: f32,
    w_bot: f32,
    w_top: f32,
    sides: usize,
) {
    let rot = glam::Quat::from_rotation_y(yaw);
    let base = verts.len() as u32;
    for i in 0..sides {
        let a = (i as f32 / sides as f32) * std::f32::consts::TAU;
        let (c, s) = (a.cos(), a.sin());
        let n_loc = glam::Vec3::new(c, 0.12, s).normalize();
        let n = (rot * n_loc).to_array();
        let pb = center + rot * glam::Vec3::new(c * rx_bot, -half_h, s * rz_bot);
        let pt = center + rot * glam::Vec3::new(c * rx_top, half_h, s * rz_top);
        verts.push(Vertex { position: pb.to_array(), normal: n, uv: [phase, w_bot] });
        verts.push(Vertex { position: pt.to_array(), normal: n, uv: [phase, w_top] });
    }
    for i in 0..sides as u32 {
        let next = (i + 1) % sides as u32;
        let a0 = base + i * 2;
        let a1 = a0 + 1;
        let b0 = base + next * 2;
        let b1 = b0 + 1;
        indices.extend_from_slice(&[a0, b0, a1, a1, b0, b1]);
    }
    // Rounded top cap
    let cap_center = verts.len() as u32;
    let top_p = center + glam::Vec3::new(0.0, half_h * 1.12, 0.0);
    verts.push(Vertex { position: top_p.to_array(), normal: [0.0, 1.0, 0.0], uv: [phase, w_top] });
    for i in 0..sides as u32 {
        let next = (i + 1) % sides as u32;
        indices.extend_from_slice(&[cap_center, base + next * 2 + 1, base + i * 2 + 1]);
    }
}

fn push_uv_sphere(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    center: glam::Vec3,
    rx: f32,
    ry: f32,
    rz: f32,
    yaw: f32,
    phase: f32,
    uv_y_bot: f32,
    uv_y_top: f32,
    segs: usize,
    rings: usize,
) {
    let rot = glam::Quat::from_rotation_y(yaw);
    let base = verts.len() as u32;
    let stride = (segs + 1) as u32;

    for r in 0..=rings {
        let v_frac = r as f32 / rings as f32;
        let phi = (v_frac - 0.5) * std::f32::consts::PI;
        let cp = phi.cos();
        let sp = phi.sin();
        let uv_y = uv_y_bot + (uv_y_top - uv_y_bot) * v_frac;

        for s in 0..=segs {
            let theta = (s as f32 / segs as f32) * std::f32::consts::TAU;
            let (ct, st) = (theta.cos(), theta.sin());
            let loc = glam::Vec3::new(ct * cp * rx, sp * ry, st * cp * rz);
            let n_loc = glam::Vec3::new(ct * cp / rx.max(0.01), sp / ry.max(0.01), st * cp / rz.max(0.01)).normalize();
            let pos = center + rot * loc;
            let n = (rot * n_loc).to_array();
            verts.push(Vertex {
                position: pos.to_array(),
                normal: n,
                uv: [phase, uv_y],
            });
        }
    }

    for r in 0..rings as u32 {
        for s in 0..segs as u32 {
            let a = base + r * stride + s;
            let b = a + 1;
            let c = a + stride;
            let d = c + 1;
            indices.extend_from_slice(&[a, c, b, b, c, d]);
        }
    }
}

fn push_oriented_limb(
    verts: &mut Vec<Vertex>,
    indices: &mut Vec<u32>,
    p0: glam::Vec3,
    p1: glam::Vec3,
    r0: f32,
    r1: f32,
    phase: f32,
    w0: f32,
    w1: f32,
    sides: usize,
) {
    let axis = p1 - p0;
    let len = axis.length();
    if len < 1e-4 {
        return;
    }
    let dir = axis / len;
    let ref_up = if dir.y.abs() < 0.92 { glam::Vec3::Y } else { glam::Vec3::X };
    let t1 = dir.cross(ref_up).normalize();
    let t2 = dir.cross(t1).normalize();
    let base = verts.len() as u32;

    for i in 0..sides {
        let a = (i as f32 / sides as f32) * std::f32::consts::TAU;
        let radial = t1 * a.cos() + t2 * a.sin();
        let n = radial.to_array();
        let b_pos = p0 + radial * r0;
        let t_pos = p1 + radial * r1;
        verts.push(Vertex { position: b_pos.to_array(), normal: n, uv: [phase, w0] });
        verts.push(Vertex { position: t_pos.to_array(), normal: n, uv: [phase, w1] });
    }
    for i in 0..sides as u32 {
        let next = (i + 1) % sides as u32;
        let a0 = base + i * 2;
        let a1 = a0 + 1;
        let b0 = base + next * 2;
        let b1 = b0 + 1;
        indices.extend_from_slice(&[a0, b0, a1, a1, b0, b1]);
    }
    let cap_idx = verts.len() as u32;
    verts.push(Vertex { position: (p1 + dir * r1 * 0.6).to_array(), normal: dir.to_array(), uv: [phase, w1] });
    for i in 0..sides as u32 {
        let next = (i + 1) % sides as u32;
        indices.extend_from_slice(&[cap_idx, base + next * 2 + 1, base + i * 2 + 1]);
    }
}

pub fn build_crowd_mesh() -> (Vec<Vertex>, Vec<u32>) {
    let mut verts = Vec::with_capacity(145000);
    let mut indices = Vec::with_capacity(240000);

    // 420 anatomical stylized stadium spectators across 6 tiered bleacher rows
    let rings: [(f32, f32, usize); 6] = [
        (6.95, -1.65, 52),
        (7.80, -1.52, 60),
        (8.68, -1.38, 68),
        (9.95, -0.85, 74),
        (11.10, -0.68, 80),
        (12.35, -0.50, 86),
    ];

    let mut hash_state: u32 = 0x51A7_91D3;
    let mut next_f = || -> f32 {
        hash_state = hash_state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((hash_state >> 8) as f32) / 16777216.0
    };

    for (r_idx, &(radius, floor_y, count)) in rings.iter().enumerate() {
        for i in 0..count {
            let jitter_a = (next_f() - 0.5) * (std::f32::consts::TAU / count as f32) * 0.42;
            let ang = (i as f32 / count as f32) * std::f32::consts::TAU
                + (r_idx as f32) * 0.19
                + jitter_a;
            let r = radius + (next_f() - 0.5) * 0.22;
            let x = ang.cos() * r;
            let z = ang.sin() * r;
            let yaw = (-x).atan2(-z) + (next_f() - 0.5) * 0.24;
            let rot = glam::Quat::from_rotation_y(yaw);
            let phase = next_f();
            let scale = 0.90 + next_f() * 0.20;
            let pose_style = next_f();
            let hat_style = next_f();

            // 1. Seated lower body / jeans resting on bleacher bench (uv.y = 0.02..0.14)
            let lap_h = 0.14 * scale;
            push_tapered_prism(
                &mut verts,
                &mut indices,
                glam::Vec3::new(x, floor_y + lap_h, z) + rot * glam::Vec3::new(0.0, 0.0, 0.06 * scale),
                0.20 * scale,
                0.18 * scale,
                0.17 * scale,
                0.13 * scale,
                lap_h,
                yaw,
                phase,
                0.02,
                0.14,
                8,
            );

            // 2. Sculpted upper torso + chest/shoulders (uv.y = 0.16..0.44)
            let torso_bot = floor_y + lap_h * 1.75;
            let torso_h = 0.25 * scale;
            let shoulder_y = torso_bot + torso_h * 1.92;
            push_tapered_prism(
                &mut verts,
                &mut indices,
                glam::Vec3::new(x, torso_bot + torso_h, z),
                0.16 * scale,
                0.11 * scale,
                0.23 * scale,
                0.13 * scale,
                torso_h,
                yaw,
                phase,
                0.16,
                0.44,
                9,
            );
            // Rounded shoulder & chest yoke cap
            push_uv_sphere(
                &mut verts,
                &mut indices,
                glam::Vec3::new(x, shoulder_y - 0.02 * scale, z),
                0.23 * scale,
                0.08 * scale,
                0.13 * scale,
                yaw,
                phase,
                0.38,
                0.44,
                8,
                2,
            );

            // 3. Neck cylinder bridging collar to head (uv.y = 0.46..0.50 -> skin)
            let neck_h = 0.055 * scale;
            push_tapered_prism(
                &mut verts,
                &mut indices,
                glam::Vec3::new(x, shoulder_y + neck_h, z),
                0.062 * scale,
                0.062 * scale,
                0.056 * scale,
                0.056 * scale,
                neck_h,
                yaw,
                phase,
                0.46,
                0.50,
                6,
            );

            // 4. Sculpted oval head with jawline (uv.y = 0.50..0.67 -> skin + subtle face shading)
            let head_r = 0.132 * scale;
            let head_c = glam::Vec3::new(x, shoulder_y + neck_h * 1.8 + head_r * 0.96, z);
            push_uv_sphere(
                &mut verts,
                &mut indices,
                head_c,
                head_r * 0.88,
                head_r * 1.08,
                head_r * 0.96,
                yaw,
                phase,
                0.50,
                0.67,
                9,
                5,
            );

            // 5. Hair / stadium baseball cap with forward visor / knit beanie (uv.y = 0.70..0.79)
            let hair_c = head_c + rot * glam::Vec3::new(0.0, head_r * 0.28, -head_r * 0.10);
            push_uv_sphere(
                &mut verts,
                &mut indices,
                hair_c,
                head_r * 0.96,
                head_r * 0.82,
                head_r * 0.98,
                yaw,
                phase,
                0.70,
                0.79,
                8,
                3,
            );
            if hat_style < 0.36 {
                // Forward-facing baseball cap brim!
                let brim_p0 = head_c + rot * glam::Vec3::new(0.0, head_r * 0.36, head_r * 0.55);
                let brim_p1 = head_c + rot * glam::Vec3::new(0.0, head_r * 0.28, head_r * 1.38);
                push_oriented_limb(
                    &mut verts,
                    &mut indices,
                    brim_p0,
                    brim_p1,
                    head_r * 0.58,
                    head_r * 0.42,
                    phase,
                    0.75,
                    0.79,
                    5,
                );
            }

            // 6. Bent 2-segment articulated arms (upper arm sleeve 0.82..0.89 -> elbow -> forearm/fist 0.90..0.99)
            let sh_l = glam::Vec3::new(x, shoulder_y - 0.03 * scale, z)
                + rot * glam::Vec3::new(-0.22 * scale, 0.0, 0.01 * scale);
            let sh_r = glam::Vec3::new(x, shoulder_y - 0.03 * scale, z)
                + rot * glam::Vec3::new(0.22 * scale, 0.0, 0.01 * scale);

            let (elb_l_off, hand_l_off, elb_r_off, hand_r_off) = if pose_style < 0.38 {
                // Both arms raised cheering
                (
                    glam::Vec3::new(-0.12, -0.05, 0.08),
                    glam::Vec3::new(-0.16, 0.24, 0.18),
                    glam::Vec3::new(0.12, -0.05, 0.08),
                    glam::Vec3::new(0.16, 0.24, 0.18),
                )
            } else if pose_style < 0.68 {
                // One arm cheering high, other relaxed on lap
                (
                    glam::Vec3::new(-0.08, -0.18, 0.08),
                    glam::Vec3::new(-0.02, -0.14, 0.22),
                    glam::Vec3::new(0.12, -0.03, 0.09),
                    glam::Vec3::new(0.14, 0.26, 0.18),
                )
            } else {
                // Clapping / leaning forward in front of chest
                (
                    glam::Vec3::new(-0.10, -0.15, 0.12),
                    glam::Vec3::new(-0.04, -0.02, 0.26),
                    glam::Vec3::new(0.10, -0.15, 0.12),
                    glam::Vec3::new(0.04, -0.02, 0.26),
                )
            };

            let elb_l = sh_l + rot * (elb_l_off * scale);
            let hand_l = sh_l + rot * (hand_l_off * scale);
            let elb_r = sh_r + rot * (elb_r_off * scale);
            let hand_r = sh_r + rot * (hand_r_off * scale);

            // Upper arm sleeves (jersey color)
            push_oriented_limb(&mut verts, &mut indices, sh_l, elb_l, 0.056 * scale, 0.048 * scale, phase, 0.82, 0.88, 5);
            push_oriented_limb(&mut verts, &mut indices, sh_r, elb_r, 0.056 * scale, 0.048 * scale, phase, 0.82, 0.88, 5);
            // Forearms + raised hands (skin tone)
            push_oriented_limb(&mut verts, &mut indices, elb_l, hand_l, 0.044 * scale, 0.040 * scale, phase, 0.90, 0.99, 5);
            push_oriented_limb(&mut verts, &mut indices, elb_r, hand_r, 0.044 * scale, 0.040 * scale, phase, 0.90, 0.99, 5);
        }
    }

    (verts, indices)
}

pub fn build_crowd_signs_mesh() -> (Vec<Vertex>, Vec<u32>) {
    let mut verts = Vec::with_capacity(2400);
    let mut indices = Vec::with_capacity(3600);

    // 56 hand-held stadium posters on wooden sticks densely distributed across all 6 bleacher rows!
    let sign_rings: [(f32, f32, usize); 5] = [
        (7.15, -1.62, 9),
        (8.15, -1.46, 10),
        (9.10, -1.32, 11),
        (10.35, -0.78, 12),
        (11.80, -0.56, 14),
    ];

    let mut hash_state: u32 = 0xBADC_0FFE;
    let mut next_f = || -> f32 {
        hash_state = hash_state.wrapping_mul(1664525).wrapping_add(1013904223);
        ((hash_state >> 8) as f32) / 16777216.0
    };

    let mut sign_idx = 0usize;
    for (r_idx, &(radius, floor_y, count)) in sign_rings.iter().enumerate() {
        for i in 0..count {
            let ang = ((i as f32 + 0.25 + (r_idx as f32) * 0.37) / count as f32) * std::f32::consts::TAU
                + (next_f() - 0.5) * 0.14;
            let r = radius + (next_f() - 0.5) * 0.26;
            let x = ang.cos() * r;
            let z = ang.sin() * r;
            let yaw = (-x).atan2(-z) + (next_f() - 0.5) * 0.26;
            let tilt = (next_f() - 0.5) * 0.22;
            let pitch = -0.14;
            let rot = glam::Quat::from_rotation_y(yaw)
                * glam::Quat::from_rotation_z(tilt)
                * glam::Quat::from_rotation_x(pitch);

            let board_w = 0.86 + next_f() * 0.32;
            let board_h = board_w * 0.54;
            let center = glam::Vec3::new(x, floor_y + 1.18 + next_f() * 0.28, z);

            // 4x4 = 16 distinct posters in assets/arena/crowd_signs.png
            let cell = sign_idx % 16;
            sign_idx += 1;
            let col = (cell % 4) as f32;
            let row = (cell / 4) as f32;
            let pad = 0.004;
            let u0 = col * 0.25 + pad;
            let u1 = (col + 1.0) * 0.25 - pad;
            let v0 = row * 0.25 + pad;
            let v1 = (row + 1.0) * 0.25 - pad;

            let hw = board_w * 0.5;
            let hh = board_h * 0.5;
            let n_front = (rot * glam::Vec3::Z).to_array();
            let base = verts.len() as u32;
            let corners = [
                (glam::Vec3::new(-hw, -hh, 0.0), [u0, v1]),
                (glam::Vec3::new(hw, -hh, 0.0), [u1, v1]),
                (glam::Vec3::new(hw, hh, 0.0), [u1, v0]),
                (glam::Vec3::new(-hw, hh, 0.0), [u0, v0]),
            ];
            for (lp, uv) in corners {
                let wp = center + rot * lp;
                verts.push(Vertex { position: wp.to_array(), normal: n_front, uv });
            }
            indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);

            // Subtle dark cardboard backing
            let n_back = (rot * (-glam::Vec3::Z)).to_array();
            let b_base = verts.len() as u32;
            let back_corners = [
                (glam::Vec3::new(hw, -hh, -0.022), [0.002, 0.002]),
                (glam::Vec3::new(-hw, -hh, -0.022), [0.002, 0.002]),
                (glam::Vec3::new(-hw, hh, -0.022), [0.002, 0.002]),
                (glam::Vec3::new(hw, hh, -0.022), [0.002, 0.002]),
            ];
            for (lp, uv) in back_corners {
                let wp = center + rot * lp;
                verts.push(Vertex { position: wp.to_array(), normal: n_back, uv });
            }
            indices.extend_from_slice(&[b_base, b_base + 1, b_base + 2, b_base, b_base + 2, b_base + 3]);

            // Wooden handle stick extending down into the spectator's hands
            let stick_top = center + rot * glam::Vec3::new(0.0, -hh + 0.04, -0.015);
            let stick_bot = center + rot * glam::Vec3::new(0.0, -hh - 0.42, -0.015);
            push_oriented_limb(&mut verts, &mut indices, stick_bot, stick_top, 0.022, 0.022, 0.002, 0.002, 0.002, 4);
        }
    }

    (verts, indices)
}

pub fn build_fighter_banner_mesh() -> (Vec<Vertex>, Vec<u32>) {
    // Vertical stadium portrait flag (1.45m x 1.45m) facing +Z with 4 vertical subdivisions for gentle breeze wave
    let mut verts = Vec::with_capacity(20);
    let mut indices = Vec::with_capacity(30);
    let rows = 4usize;
    let hw = 0.72f32;
    let hh = 0.72f32;
    for r in 0..=rows {
        let t = r as f32 / rows as f32;
        let y = hh - t * (hh * 2.0);
        verts.push(Vertex { position: [-hw, y, 0.0], normal: [0.0, 0.0, 1.0], uv: [0.0, t] });
        verts.push(Vertex { position: [hw, y, 0.0], normal: [0.0, 0.0, 1.0], uv: [1.0, t] });
    }
    for r in 0..rows as u32 {
        let a = r * 2;
        let b = a + 1;
        let c = a + 2;
        let d = a + 3;
        indices.extend_from_slice(&[a, c, b, b, c, d]);
    }
    (verts, indices)
}
