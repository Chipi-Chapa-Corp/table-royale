struct CameraUniform {
    view_proj: mat4x4<f32>,
    light_view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    time_and_flags: vec4<f32>, // x=time, y=sudden_death, z=arena_radius, w=turntable_angle
    fighter0_pos_r: vec4<f32>, // xyz = fighter 0 core pos, w = footprint radius
    fighter1_pos_r: vec4<f32>, // xyz = fighter 1 core pos, w = footprint radius
    vfx_params: vec4<f32>,     // x = crowd_excitement (0..1), y = ko_dim (0..1), z = unused, w = unused
};

struct ObjectUniform {
    model: mat4x4<f32>,
    normal_mat: mat4x4<f32>,
    tint: vec4<f32>,      // rgb = color tint, a = use_texture (1.0=yes, 0.0=solid) or vfx alpha
    extra: vec4<f32>,     // x = roughness, y = metallic, z = kind, w = broken / vfx progress
    // kind:
    //   0 = authentic furniture part (studio PBR + real 3x3 PCF shadows)
    //   1 = photorealistic worn concrete & brushed-steel combat deck
    //   2 = textured industrial steel & brushed-brass curved guard rail
    //   3 = studio amphitheater floor
    //   4 = jagged wood/plastic/metal debris shard
    //   5 = stepped architectural amphitheater tiers
    //   6 = translucent radial shockwave + kinetic impact flash ring
    //   7 = soft billowing 3D impact dust & sawdust cloud
    //   8 = dense dressed stadium crowd with waving arms (smooth organic cheering, ZERO shaking!)
    //   9 = bright hot 3D kinetic hit-flash burst & spark flare
    //  10 = hand-held textured stadium fan slogan posters (bobbing with crowd)
    //  11 = hanging active-fighter portrait banners (gentle stadium breeze wave)
};

@group(0) @binding(0)
var<uniform> camera: CameraUniform;
@group(0) @binding(1)
var t_shadow: texture_depth_2d;
@group(0) @binding(2)
var s_shadow: sampler_comparison;

@group(1) @binding(0)
var<uniform> object: ObjectUniform;

@group(2) @binding(0)
var t_albedo: texture_2d<f32>;
@group(2) @binding(1)
var s_albedo: sampler;

struct VertexIn {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOut {
    @builtin(position) clip_pos: vec4<f32>,
    @location(0) world_pos: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

@vertex
fn vs_shadow(v: VertexIn) -> @builtin(position) vec4<f32> {
    let wp = object.model * vec4<f32>(v.position, 1.0);
    return camera.light_view_proj * wp;
}

@vertex
fn vs_main(v: VertexIn) -> VertexOut {
    var out: VertexOut;
    var local_pos = v.position;
    let kind = i32(object.extra.z + 0.5);

    if (kind == 8) {
        // Constant natural cheer cadence — excitement ONLY scales amplitude (ZERO violent phase jumps!)
        let t = camera.time_and_flags.x;
        let excitement = clamp(camera.vfx_params.x, 0.0, 1.0);
        let phase = v.uv.x * 6.283185;
        let h_weight = v.uv.y;

        let sway = sin(t * 1.85 + phase) * 0.024 * clamp(h_weight * 1.6, 0.0, 1.0);
        let hop = max(sin(t * 4.8 + phase * 1.9), 0.0);
        let body_hop = hop * hop * (0.024 + 0.32 * excitement);
        local_pos.y += sway + body_hop;

        // Articulated bent arms (uv.y >= 0.82): pump & shoot skyward on hits, breaks, and KO!
        if (h_weight > 0.81) {
            let arm_tip = clamp((h_weight - 0.82) / 0.17, 0.0, 1.0);
            let pump = 0.55 + 0.45 * sin(t * 6.4 + phase * 2.7);
            local_pos.y += arm_tip * (0.04 + 0.34 * excitement * pump);
        }
    } else if (kind == 10) {
        // Hand-held fan slogan posters bob & wave enthusiastically with the crowd
        let t = camera.time_and_flags.x;
        let excitement = clamp(camera.vfx_params.x, 0.0, 1.0);
        let phase = atan2(local_pos.z, local_pos.x) * 4.0 + length(local_pos.xz) * 0.65;
        let hop = max(sin(t * 4.8 + phase), 0.0);
        local_pos.y += hop * hop * (0.04 + 0.36 * excitement) + sin(t * 2.3 + phase) * 0.045;
    } else if (kind == 11) {
        // Hanging fighter portrait banners flutter subtly in stadium air
        let t = camera.time_and_flags.x;
        let excitement = clamp(camera.vfx_params.x, 0.0, 1.0);
        let hang_t = clamp(v.uv.y, 0.0, 1.0);
        local_pos.z += sin(t * 2.5 + v.uv.y * 3.8 + v.uv.x * 2.2) * (0.025 + 0.055 * excitement) * hang_t;
    }

    let wp = object.model * vec4<f32>(local_pos, 1.0);
    out.world_pos = wp.xyz;
    out.world_normal = normalize((object.normal_mat * vec4<f32>(v.normal, 0.0)).xyz);
    out.uv = v.uv;
    out.clip_pos = camera.view_proj * wp;
    return out;
}

fn aces_tonemap(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn hash21(p: vec2<f32>) -> f32 {
    let p3 = fract(vec3<f32>(p.x, p.y, p.x) * 0.1031);
    let d = dot(p3, vec3<f32>(p3.y + 33.33, p3.z + 33.33, p3.x + 33.33));
    return fract((p3.x + p3.y) * d);
}

fn value_noise(p: vec2<f32>) -> f32 {
    let i = floor(p);
    let f = fract(p);
    let u = f * f * (3.0 - 2.0 * f);
    let a = hash21(i);
    let b = hash21(i + vec2<f32>(1.0, 0.0));
    let c = hash21(i + vec2<f32>(0.0, 1.0));
    let d = hash21(i + vec2<f32>(1.0, 1.0));
    return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm(p: vec2<f32>) -> f32 {
    var v = 0.0;
    var amp = 0.5;
    var q = p;
    for (var i = 0; i < 4; i++) {
        v += amp * value_noise(q);
        q = q * 2.04 + vec2<f32>(17.3, 9.1);
        amp *= 0.5;
    }
    return v;
}

fn sample_shadow_pcf(world_pos: vec3<f32>, n: vec3<f32>) -> f32 {
    let key_dir = normalize(vec3<f32>(0.42, 0.90, 0.36));
    let ndl = max(dot(n, key_dir), 0.0);
    let offset_pos = world_pos + n * 0.016 + key_dir * 0.012;
    let light_clip = camera.light_view_proj * vec4<f32>(offset_pos, 1.0);
    let ndc = light_clip.xyz / max(light_clip.w, 1e-4);
    let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
    let depth = ndc.z;

    let in_bounds = uv.x > 0.01 && uv.x < 0.99 && uv.y > 0.01 && uv.y < 0.99 && depth > 0.0 && depth < 1.0;
    let bias = max(0.0026 * (1.0 - ndl), 0.0008);
    let texel = 1.0 / 1024.0;
    let cmp_depth = clamp(depth - bias, 0.0, 1.0);

    var acc = 0.0;
    for (var dy = -1; dy <= 1; dy++) {
        for (var dx = -1; dx <= 1; dx++) {
            let off = vec2<f32>(f32(dx), f32(dy)) * texel * 1.45;
            acc += textureSampleCompare(t_shadow, s_shadow, clamp(uv + off, vec2<f32>(0.001), vec2<f32>(0.999)), cmp_depth);
        }
    }
    let lit = acc / 9.0;
    return select(1.0, mix(0.24, 1.0, lit), in_bounds);
}

fn contact_ao(world_xz: vec2<f32>, f_pos: vec4<f32>) -> f32 {
    if (f_pos.y < -0.5) {
        return 1.0;
    }
    let d = length(world_xz - f_pos.xz);
    let h = max(f_pos.y, 0.0);
    let radius = f_pos.w * (0.88 + h * 0.32);
    let strength = clamp(0.40 - h * 0.28, 0.04, 0.40);
    let s = smoothstep(radius * 0.20, radius * 1.30, d);
    return mix(1.0 - strength, 1.0, s);
}

@fragment
fn fs_main(in: VertexOut) -> @location(0) vec4<f32> {
    let kind = i32(object.extra.z + 0.5);
    let sudden = camera.time_and_flags.y;
    let arena_r = camera.time_and_flags.z;
    let tt_ang = camera.time_and_flags.w;

    if (kind == 6) {
        // Multi-ring kinetic ground shockwave
        let r = length(in.uv);
        let ang = atan2(in.uv.y, in.uv.x);
        let prog = clamp(object.extra.w, 0.0, 1.0);
        let ring_r = mix(0.12, 0.95, prog);
        let width = mix(0.055, 0.024, prog);
        let outer = exp(-pow((r - ring_r) / width, 2.0));
        let inner = exp(-pow((r - ring_r * 0.62) / (width * 1.6), 2.0)) * 0.42;
        let rays = pow(abs(cos(ang * 8.0 + prog * 1.5)), 12.0) * exp(-r * 3.4) * (1.0 - prog) * 0.85;
        let fade = (1.0 - prog) * (1.0 - prog);
        let alpha = (outer + inner + rays) * fade * object.tint.a;
        if (alpha < 0.01) {
            discard;
        }
        let hot = mix(object.tint.rgb, vec3<f32>(1.0, 0.97, 0.90), clamp(rays + outer * 0.45, 0.0, 1.0));
        return vec4<f32>(aces_tonemap(hot * 1.65), clamp(alpha, 0.0, 0.92));
    }

    if (kind == 7) {
        // Soft billowing 3D impact dust & sawdust puff
        let r = length(in.uv);
        if (r > 1.0) {
            discard;
        }
        let prog = clamp(object.extra.w, 0.0, 1.0);
        let seed_off = vec2<f32>(object.extra.x * 11.7, object.extra.y * 19.3);
        let n_val = fbm(in.uv * 2.5 + seed_off + vec2<f32>(prog * 0.55, -prog * 0.75));
        let radial = smoothstep(1.0, 0.16, r + (n_val - 0.5) * 0.44);
        let env = smoothstep(0.0, 0.10, prog) * pow(1.0 - prog, 1.35);
        let alpha = radial * env * object.tint.a;
        if (alpha < 0.012) {
            discard;
        }
        let lit = mix(object.tint.rgb * 0.56, object.tint.rgb * 1.20, clamp(in.uv.y * 0.45 + 0.55 + n_val * 0.22, 0.0, 1.0));
        return vec4<f32>(aces_tonemap(lit), clamp(alpha, 0.0, 0.78));
    }

    if (kind == 9) {
        // Blinding 3D kinetic hit-flash starburst at exact point of impact!
        let r = length(in.uv);
        if (r > 1.0) {
            discard;
        }
        let ang = atan2(in.uv.y, in.uv.x);
        let prog = clamp(object.extra.w, 0.0, 1.0);
        let core = exp(-r * r * 14.0);
        let spikes = pow(abs(cos(ang * 4.0 + object.extra.x)), 16.0) * exp(-r * 2.8);
        let spikes2 = pow(abs(cos(ang * 4.0 + object.extra.x + 0.785)), 22.0) * exp(-r * 3.8) * 0.65;
        let fade = pow(1.0 - prog, 1.8);
        let intensity = (core * 1.3 + spikes * 1.1 + spikes2) * fade;
        let alpha = clamp(intensity * object.tint.a, 0.0, 0.96);
        if (alpha < 0.015) {
            discard;
        }
        let col = mix(object.tint.rgb, vec3<f32>(1.0, 0.99, 0.95), clamp(core * 1.2, 0.0, 1.0));
        return vec4<f32>(aces_tonemap(col * 2.2), alpha);
    }

    var n = normalize(in.world_normal);
    let view_dir = normalize(camera.camera_pos.xyz - in.world_pos);

    var albedo = object.tint.rgb;
    var roughness = object.extra.x;
    var metallic = object.extra.y;
    var emissive = vec3<f32>(0.0);
    var ao_mul = 1.0;

    if (kind == 1) {
        // REAL PHOTOGRAPHIC CONCRETE ARENA DECK (Poly Haven CC0 concrete_floor_worn_001)
        let r = length(in.world_pos.xz);
        let rn = r / max(arena_r, 0.1);
        let is_top = in.world_pos.y > -0.02;

        let tex_main = textureSample(t_albedo, s_albedo, in.world_pos.xz * 0.30).rgb;
        let tex_detail = textureSample(t_albedo, s_albedo, in.world_pos.xz * 0.92 + vec2<f32>(0.37, 0.71)).rgb;
        let photo = tex_main * (0.72 + 0.52 * tex_detail);
        let lum = dot(photo, vec3<f32>(0.299, 0.587, 0.114));
        let dx = dpdx(lum);
        let dz = dpdy(lum);

        if (is_top) {
            // Subtle crisp photographic micro-bump from texture luminance gradient
            n = normalize(vec3<f32>(-dx * 3.2, 1.0, -dz * 3.2));

            // Deep moody honed charcoal-concrete grading with overhead arena spotlight cone
            let spot = exp(-r * r * 0.060);
            var deck = photo * vec3<f32>(0.42, 0.43, 0.46) * (0.74 + 0.42 * spot);

            // Clean architectural combat circle inlay (r = 2.75m)
            let outer_inlay = smoothstep(0.018, 0.004, abs(r - 2.75));
            deck = mix(deck, vec3<f32>(0.64, 0.52, 0.34), outer_inlay * 0.85);

            roughness = clamp(0.68 - lum * 0.32 - outer_inlay * 0.30, 0.24, 0.88);
            metallic = mix(0.06, 0.65, outer_inlay);

            // Static architectural dark concrete center championship circle (ZERO spinning!)
            if (r < 1.48) {
                let tang = atan2(in.world_pos.z, in.world_pos.x);
                let ticks = smoothstep(0.010, 0.0, abs(sin(tang * 2.0))) * step(1.18, r);
                let center_dot = smoothstep(0.22, 0.19, r);
                var center_slab = photo * vec3<f32>(0.36, 0.38, 0.42);
                center_slab = mix(center_slab, vec3<f32>(0.64, 0.52, 0.34), ticks * 0.58);
                center_slab = mix(center_slab, vec3<f32>(0.52, 0.44, 0.30) * (0.7 + 0.5 * lum), center_dot * 0.55);
                deck = center_slab;
                roughness = clamp(0.54 - lum * 0.20, 0.24, 0.72);
                metallic = 0.22;
            }

            // Static recessed brushed-brass center ring (glows warm amber in overtime)
            let tt_ring = smoothstep(0.025, 0.005, abs(r - 1.48));
            let ring_col = mix(vec3<f32>(0.68, 0.56, 0.36), vec3<f32>(0.96, 0.42, 0.18), sudden);
            deck = mix(deck, ring_col, tt_ring * 0.94);
            emissive += vec3<f32>(0.55, 0.20, 0.06) * tt_ring * sudden * 0.75;

            // Perimeter curb + crisp tactile painted hazard chevrons ONLY at the 4 open drop-off cliffs
            if (rn > 0.89) {
                let ang = atan2(in.world_pos.z, in.world_pos.x);
                let curb_edge = smoothstep(0.89, 0.91, rn);
                let outer_strip = smoothstep(0.96, 0.98, rn);
                let gap_open = cos(4.0 * ang);
                let is_gap = smoothstep(0.08, 0.32, gap_open);
                let chevron = step(0.5, fract(ang * 14.0 + rn * 2.2));
                let paint_wear = 0.72 + 0.40 * lum;
                let gap_col = mix(deck * 0.75, vec3<f32>(0.78, 0.48, 0.16) * paint_wear, chevron * 0.72 * is_gap);
                let curb = mix(gap_col, vec3<f32>(0.60, 0.49, 0.31) * paint_wear, outer_strip * 0.85);
                deck = mix(deck, curb, curb_edge);
                roughness = 0.48;
                metallic = 0.28;
            }

            // Grounded soft contact AO ONLY (ZERO cheap glowing rings under furniture!)
            ao_mul = min(contact_ao(in.world_pos.xz, camera.fighter0_pos_r), contact_ao(in.world_pos.xz, camera.fighter1_pos_r));
            albedo = deck;
        } else {
            // Textured dark concrete & brass lip deck edge
            let brass_lip = smoothstep(-0.04, -0.02, in.world_pos.y);
            albedo = mix(photo * vec3<f32>(0.24, 0.25, 0.28), vec3<f32>(0.56, 0.46, 0.29), brass_lip * 0.80);
            roughness = 0.50;
            metallic = 0.34;
        }
    } else if (kind == 2) {
        // REAL PHOTOGRAPHIC WEATHERED INDUSTRIAL METAL GUARD RAILS (Poly Haven CC0)
        let metal_tex = textureSample(t_albedo, s_albedo, in.uv).rgb;
        let lum = dot(metal_tex, vec3<f32>(0.299, 0.587, 0.114));
        let is_top_rail = smoothstep(0.35, 0.38, in.world_pos.y);
        let is_mid_rail = smoothstep(0.21, 0.24, in.world_pos.y) * (1.0 - smoothstep(0.30, 0.33, in.world_pos.y));
        var col = metal_tex * vec3<f32>(0.26, 0.28, 0.32);
        col = mix(col, metal_tex * vec3<f32>(0.52, 0.54, 0.58), is_mid_rail * 0.85);
        col = mix(col, vec3<f32>(0.72, 0.58, 0.36) * (0.65 + 0.55 * lum), is_top_rail * 0.92);
        albedo = col;
        roughness = clamp(mix(0.48, 0.24, is_top_rail) - lum * 0.12, 0.16, 0.65);
        metallic = mix(0.62, 0.86, is_top_rail);
    } else if (kind == 0) {
        if (object.tint.a > 0.5) {
            albedo = textureSample(t_albedo, s_albedo, in.uv).rgb * object.tint.rgb;
        }
        if (object.extra.w > 0.5) {
            albedo *= 0.72;
        }
    } else if (kind == 4) {
        let g = 0.82 + 0.30 * fbm(in.world_pos.xz * 18.0 + in.uv * 4.0);
        albedo = object.tint.rgb * g;
        roughness = 0.52;
        metallic = 0.14;
    } else if (kind == 3) {
        let r = length(in.world_pos.xz);
        let fade = exp(-r * r * 0.010);
        albedo = mix(vec3<f32>(0.024, 0.027, 0.035), vec3<f32>(0.058, 0.064, 0.078), fade);
        roughness = 0.82;
        metallic = 0.06;
    } else if (kind == 5) {
        albedo = object.tint.rgb;
        let riser_glow1 = smoothstep(0.05, 0.0, abs(in.world_pos.y - (-1.67))) * step(6.1, length(in.world_pos.xz));
        let riser_glow2 = smoothstep(0.05, 0.0, abs(in.world_pos.y - (-0.87))) * step(9.1, length(in.world_pos.xz));
        let excitement = clamp(camera.vfx_params.x, 0.0, 1.0);
        emissive += vec3<f32>(0.85, 0.58, 0.28) * (riser_glow1 + riser_glow2) * (0.24 + 0.38 * excitement);
        roughness = 0.68;
        metallic = 0.18;
    } else if (kind == 8) {
        // Dense recognizable dressed stadium spectators (team jerseys + streetwear + skin + hair + waving arms)
        let phase = in.uv.x;
        let region = in.uv.y;
        let dist_fade = clamp(1.0 - (length(in.world_pos.xz) - 7.0) / 8.8, 0.46, 0.98);
        let h1 = fract(phase * 17.31);
        let h2 = fract(phase * 43.77);

        // Team jersey vs streetwear color (Blue Corner left arc, Red Corner right arc)
        let is_blue_side = in.world_pos.x < 0.0;
        var jersey = vec3<f32>(0.22, 0.25, 0.31);
        if (h1 < 0.62) {
            if (is_blue_side) {
                if (h2 < 0.38) { jersey = vec3<f32>(0.16, 0.44, 0.84); }
                else if (h2 < 0.72) { jersey = vec3<f32>(0.24, 0.56, 0.92); }
                else { jersey = vec3<f32>(0.12, 0.30, 0.62); }
            } else {
                if (h2 < 0.38) { jersey = vec3<f32>(0.80, 0.22, 0.21); }
                else if (h2 < 0.72) { jersey = vec3<f32>(0.90, 0.34, 0.27); }
                else { jersey = vec3<f32>(0.58, 0.14, 0.16); }
            }
        } else {
            let sw = floor(h2 * 5.0);
            if (sw < 1.0) { jersey = vec3<f32>(0.76, 0.58, 0.22); }
            else if (sw < 2.0) { jersey = vec3<f32>(0.20, 0.46, 0.34); }
            else if (sw < 3.0) { jersey = vec3<f32>(0.68, 0.66, 0.62); }
            else if (sw < 4.0) { jersey = vec3<f32>(0.42, 0.24, 0.48); }
            else { jersey = vec3<f32>(0.26, 0.28, 0.34); }
        }
        // Subtle horizontal jersey chest stripe & collar detail
        if (region > 0.28 && region < 0.36 && h1 < 0.56) {
            jersey = mix(jersey, vec3<f32>(0.92, 0.93, 0.95), 0.38);
        }
        if (region > 0.41 && region < 0.45) {
            jersey *= 0.78;
        }

        // Seated jeans / dark stadium trousers
        let pants = mix(vec3<f32>(0.10, 0.12, 0.17), vec3<f32>(0.17, 0.19, 0.24), h2);

        // Diverse natural skin tones
        let sk = floor(fract(phase * 29.13) * 5.0);
        var skin = vec3<f32>(0.78, 0.60, 0.48);
        if (sk < 1.0) { skin = vec3<f32>(0.84, 0.67, 0.55); }
        else if (sk < 2.0) { skin = vec3<f32>(0.72, 0.52, 0.39); }
        else if (sk < 3.0) { skin = vec3<f32>(0.56, 0.38, 0.27); }
        else if (sk < 4.0) { skin = vec3<f32>(0.36, 0.24, 0.18); }

        // Hair / team baseball cap / beanie colors
        let hr = floor(fract(phase * 61.9) * 5.0);
        var hair = vec3<f32>(0.10, 0.08, 0.07);
        if (hr < 1.0) { hair = vec3<f32>(0.26, 0.16, 0.10); }
        else if (hr < 2.0) { hair = vec3<f32>(0.56, 0.42, 0.24); }
        else if (hr < 3.0) { hair = jersey * 0.82; }
        else if (hr < 4.0) { hair = vec3<f32>(0.16, 0.18, 0.23); }

        let to_center = normalize(vec3<f32>(-in.world_pos.x, 0.32, -in.world_pos.z));
        var col = jersey;
        if (region < 0.15) {
            col = pants;
        } else if (region >= 0.45 && region < 0.69) {
            col = skin;
            // Subtle human facial brow/eye-line & chin AO so heads read as faces, not blank spheres!
            let facing_center = max(dot(n, to_center), 0.0);
            let brow_shade = smoothstep(0.56, 0.60, region) * (1.0 - smoothstep(0.61, 0.64, region)) * smoothstep(0.60, 0.92, facing_center);
            let neck_ao = smoothstep(0.53, 0.46, region);
            col *= (1.0 - brow_shade * 0.26 - neck_ao * 0.18);
        } else if (region >= 0.69 && region < 0.81) {
            col = hair;
        } else if (region >= 0.89) {
            col = skin;
        }

        // Subtle bleacher-seat vertical AO gradient
        let seat_ao = mix(0.62, 1.0, clamp(region * 2.4, 0.0, 1.0));
        albedo = col * dist_fade * seat_ao;
        roughness = 0.84;
        metallic = 0.02;
        let rim_crowd = pow(max(dot(n, to_center), 0.0), 1.8);
        let excitement = clamp(camera.vfx_params.x, 0.0, 1.0);
        emissive += col * (0.06 + 0.16 * excitement) * rim_crowd * dist_fade;
    } else if (kind == 10) {
        // Hand-held textured stadium slogan posters
        let tex = textureSample(t_albedo, s_albedo, in.uv).rgb;
        albedo = tex;
        roughness = 0.76;
        metallic = 0.02;
        let excitement = clamp(camera.vfx_params.x, 0.0, 1.0);
        emissive += tex * (0.14 + 0.12 * excitement);
    } else if (kind == 11) {
        // Hanging active-fighter studio portrait stadium banners with team corner frame
        let tex = textureSample(t_albedo, s_albedo, in.uv).rgb;
        let bx = min(in.uv.x, 1.0 - in.uv.x);
        let by = min(in.uv.y, 1.0 - in.uv.y);
        let border = step(min(bx, by), 0.045);
        let col = mix(tex, object.tint.rgb, border);
        albedo = col;
        roughness = 0.58;
        metallic = 0.06;
        let excitement = clamp(camera.vfx_params.x, 0.0, 1.0);
        emissive += col * (0.24 + 0.16 * excitement) + object.tint.rgb * border * (0.22 + 0.25 * excitement);
    }

    // Real 3x3 PCF shadow map sampling for floor + furniture + rails
    var shadow_mul = 1.0;
    if (kind == 0 || kind == 1 || kind == 2 || kind == 4) {
        shadow_mul = sample_shadow_pcf(in.world_pos, n);
    }

    // Studio key + cool fill + rim + hemisphere bounce lighting
    let key_dir = normalize(vec3<f32>(0.42, 0.90, 0.36));
    let fill_dir = normalize(vec3<f32>(-0.72, 0.42, -0.45));
    let back_dir = normalize(vec3<f32>(-0.18, 0.58, -0.80));

    let ndl_key = max(dot(n, key_dir), 0.0);
    let ndl_fill = max(dot(n, fill_dir), 0.0);
    let ndl_back = max(dot(n, back_dir), 0.0);

    let half_vec = normalize(key_dir + view_dir);
    let spec_pow = mix(128.0, 14.0, clamp(roughness, 0.08, 0.95));
    let fresnel = pow(1.0 - max(dot(n, view_dir), 0.0), 4.0);
    let spec_str = (mix(0.06, 0.55, metallic) + fresnel * 0.14) * (1.0 - roughness * 0.62);
    let spec = pow(max(dot(n, half_vec), 0.0), spec_pow) * spec_str;
    let rim = fresnel * (1.0 - roughness * 0.5) * 0.20 * max(n.y + 0.3, 0.0);

    let sky_t = clamp(n.y * 0.5 + 0.5, 0.0, 1.0);
    let hemi = mix(vec3<f32>(0.15, 0.16, 0.19), vec3<f32>(0.42, 0.44, 0.50), sky_t);
    let ao = clamp(0.76 + 0.24 * smoothstep(-0.1, 0.55, in.world_pos.y), 0.72, 1.0) * ao_mul;

    let key_col = vec3<f32>(1.42, 1.35, 1.24) * ndl_key * shadow_mul;
    let fill_col = vec3<f32>(0.40, 0.48, 0.58) * ndl_fill;
    let back_col = vec3<f32>(0.32, 0.31, 0.36) * ndl_back;

    var color = albedo * (hemi * ao + key_col + fill_col + back_col)
        + vec3<f32>(spec * shadow_mul) * mix(vec3<f32>(1.0), albedo, metallic * 0.6)
        + vec3<f32>(0.68, 0.76, 0.90) * rim
        + emissive;

    let ko_dim = clamp(camera.vfx_params.y, 0.0, 1.0);
    if (ko_dim > 0.01 && kind != 0 && kind != 4) {
        color *= (1.0 - ko_dim * 0.20);
    }

    color = aces_tonemap(color);
    return vec4<f32>(color, 1.0);
}
