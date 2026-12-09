use std::collections::HashMap;
use std::sync::Arc;

use arena_core::{ArenaSnapshot, BuiltinRoster};
use bytemuck::{Pod, Zeroable};
use eframe::egui_wgpu::{self, wgpu};
use glam::{Mat4, Quat, Vec3};
use wgpu::util::DeviceExt;

use crate::mesh_loader::{
    Vertex, build_billboard_quad_mesh, build_crowd_mesh, build_crowd_signs_mesh,
    build_curved_barrier_mesh, build_cylinder_mesh, build_fighter_banner_mesh,
    build_flat_quad_mesh, build_ring_annulus_mesh, build_shard_mesh, build_unit_box_mesh,
    load_glb_fighter,
};

const MAX_DRAW_OBJECTS: usize = 512;
const MSAA_SAMPLES: u32 = 4;
const SHADOW_MAP_SIZE: u32 = 1024;
const ARENA_DECK_JPG: &[u8] = include_bytes!("../../../assets/arena/deck_albedo.jpg");
const ARENA_RAIL_JPG: &[u8] = include_bytes!("../../../assets/arena/rail_albedo.jpg");
const CROWD_SIGNS_PNG: &[u8] = include_bytes!("../../../assets/arena/crowd_signs.png");

#[cfg(not(target_arch = "wasm32"))]
fn fighter_banner_bytes(fid: &str) -> Option<&'static [u8]> {
    match fid {
        "wooden_table" => Some(include_bytes!("../../../assets/arena/banners/wooden_table.jpg")),
        "monobloc_chair" => Some(include_bytes!("../../../assets/arena/banners/monobloc_chair.jpg")),
        "drawer_cabinet" => Some(include_bytes!("../../../assets/arena/banners/drawer_cabinet.jpg")),
        "barber_chair" => Some(include_bytes!("../../../assets/arena/banners/barber_chair.jpg")),
        "vintage_cabinet" => Some(include_bytes!("../../../assets/arena/banners/vintage_cabinet.jpg")),
        "gothic_cabinet" => Some(include_bytes!("../../../assets/arena/banners/gothic_cabinet.jpg")),
        "gothic_commode" => Some(include_bytes!("../../../assets/arena/banners/gothic_commode.jpg")),
        "office_desk" => Some(include_bytes!("../../../assets/arena/banners/office_desk.jpg")),
        "bar_stool" => Some(include_bytes!("../../../assets/arena/banners/bar_stool.jpg")),
        "rocking_chair" => Some(include_bytes!("../../../assets/arena/banners/rocking_chair.jpg")),
        "velvet_sofa" => Some(include_bytes!("../../../assets/arena/banners/velvet_sofa.jpg")),
        "tufted_ottoman" => Some(include_bytes!("../../../assets/arena/banners/tufted_ottoman.jpg")),
        "school_desk" => Some(include_bytes!("../../../assets/arena/banners/school_desk.jpg")),
        "picnic_table" => Some(include_bytes!("../../../assets/arena/banners/picnic_table.jpg")),
        "tool_cart" => Some(include_bytes!("../../../assets/arena/banners/tool_cart.jpg")),
        "treasure_chest" => Some(include_bytes!("../../../assets/arena/banners/treasure_chest.jpg")),
        "electric_stove" => Some(include_bytes!("../../../assets/arena/banners/electric_stove.jpg")),
        "folding_screen" => Some(include_bytes!("../../../assets/arena/banners/folding_screen.jpg")),
        "tool_chest" => Some(include_bytes!("../../../assets/arena/banners/tool_chest.jpg")),
        "wheelchair" => Some(include_bytes!("../../../assets/arena/banners/wheelchair.jpg")),
        "folding_table" => Some(include_bytes!("../../../assets/arena/banners/folding_table.jpg")),
        "folding_chair" => Some(include_bytes!("../../../assets/arena/banners/folding_chair.jpg")),
        "folding_stool" => Some(include_bytes!("../../../assets/arena/banners/folding_stool.jpg")),
        "dynasty_cabinet" => Some(include_bytes!("../../../assets/arena/banners/dynasty_cabinet.jpg")),
        "step_ladder" => Some(include_bytes!("../../../assets/arena/banners/step_ladder.jpg")),
        _ => None,
    }
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct CameraUniform {
    view_proj: [[f32; 4]; 4],
    light_view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    time_and_flags: [f32; 4],
    fighter0_pos_r: [f32; 4],
    fighter1_pos_r: [f32; 4],
    vfx_params: [f32; 4],
}

#[repr(C)]
#[derive(Copy, Clone, Pod, Zeroable)]
struct ObjectUniform {
    model: [[f32; 4]; 4],
    normal_mat: [[f32; 4]; 4],
    tint: [f32; 4],
    extra: [f32; 4],
}

#[derive(Clone, Debug)]
pub struct CameraOrbit {
    pub yaw: f32,
    pub pitch: f32,
    pub distance: f32,
    pub target: Vec3,
    pub auto_orbit: bool,
    pub shake_offset: Vec3,
}

impl Default for CameraOrbit {
    fn default() -> Self {
        Self {
            yaw: 0.64,
            pitch: 0.44,
            distance: 7.2,
            target: Vec3::new(0.0, 0.35, 0.0),
            auto_orbit: false,
            shake_offset: Vec3::ZERO,
        }
    }
}

impl CameraOrbit {
    pub fn camera_position(&self) -> Vec3 {
        let target = self.target + self.shake_offset;
        target
            + Vec3::new(
                self.distance * self.pitch.cos() * self.yaw.sin(),
                self.distance * self.pitch.sin(),
                self.distance * self.pitch.cos() * self.yaw.cos(),
            )
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        let target = self.target + self.shake_offset;
        let cam_pos = self.camera_position();
        let view = Mat4::look_at_rh(cam_pos, target, Vec3::Y);
        let proj = Mat4::perspective_rh(40.0_f32.to_radians(), aspect.max(0.1), 0.1, 140.0);
        proj * view
    }

    pub fn project_to_screen(&self, world_pos: Vec3, rect: eframe::egui::Rect) -> Option<eframe::egui::Pos2> {
        let vp = self.view_proj(rect.width() / rect.height().max(1.0));
        let clip = vp * world_pos.extend(1.0);
        if clip.w <= 0.1 {
            return None;
        }
        let ndc = clip.truncate() / clip.w;
        if ndc.x.abs() > 1.2 || ndc.y.abs() > 1.2 {
            return None;
        }
        let x = rect.left() + (ndc.x * 0.5 + 0.5) * rect.width();
        let y = rect.top() + (0.5 - ndc.y * 0.5) * rect.height();
        Some(eframe::egui::pos2(x, y))
    }
}

#[derive(Clone)]
pub struct ActiveSpark {
    pub pos: Vec3,
    pub vel: Vec3,
    pub rot: Vec3,
    pub ang_vel: Vec3,
    pub life: f32,
    pub max_life: f32,
    pub color: [f32; 3],
    pub dims: [f32; 3],
}

#[derive(Clone)]
pub struct ActiveShockwave {
    pub pos: Vec3,
    pub life: f32,
    pub max_life: f32,
    pub max_radius: f32,
    pub color: [f32; 3],
    pub alpha: f32,
}

#[derive(Clone)]
pub struct ActiveDust {
    pub pos: Vec3,
    pub vel: Vec3,
    pub life: f32,
    pub max_life: f32,
    pub start_radius: f32,
    pub end_radius: f32,
    pub color: [f32; 3],
    pub alpha: f32,
    pub seed: [f32; 2],
}

#[derive(Clone)]
pub struct ActiveFlash {
    pub pos: Vec3,
    pub life: f32,
    pub max_life: f32,
    pub radius: f32,
    pub angle: f32,
    pub color: [f32; 3],
}

struct GpuMesh {
    vertex_buf: wgpu::Buffer,
    index_buf: wgpu::Buffer,
    index_count: u32,
    tex_bind_group_idx: Option<usize>,
    base_color: [f32; 4],
    roughness: f32,
    metallic: f32,
}

struct GpuFighter {
    parts: HashMap<String, Vec<GpuMesh>>,
    textures: Vec<wgpu::BindGroup>,
}

struct OffscreenTarget {
    width: u32,
    height: u32,
    msaa_view: wgpu::TextureView,
    resolve_view: wgpu::TextureView,
    depth_view: wgpu::TextureView,
    blit_bind_group: wgpu::BindGroup,
}

struct DrawCommand {
    fighter_id: Option<String>,
    part_id: Option<String>,
    submesh_idx: usize,
    mesh_kind: PrimitiveMesh,
    casts_shadow: bool,
    uniform: ObjectUniform,
}

#[derive(Clone, Copy)]
enum PrimitiveMesh {
    FighterPart,
    ArenaDeck,
    UnitBox,
    Shard,
    CurvedRail,
    RingTier1,
    RingTier2,
    Crowd,
    CrowdSigns,
    FighterBanner,
    ShockwaveQuad,
    BillboardQuad,
}

pub struct ArenaGpuResources {
    shadow_pipeline: wgpu::RenderPipeline,
    scene_pipeline: wgpu::RenderPipeline,
    vfx_pipeline: wgpu::RenderPipeline,
    blit_pipeline: wgpu::RenderPipeline,
    blit_bgl: wgpu::BindGroupLayout,
    target_format: wgpu::TextureFormat,
    blit_sampler: wgpu::Sampler,

    camera_buf: wgpu::Buffer,
    camera_bg: wgpu::BindGroup,
    shadow_camera_bg: wgpu::BindGroup,
    shadow_view: wgpu::TextureView,

    object_buf: wgpu::Buffer,
    object_bg: wgpu::BindGroup,
    object_stride: usize,
    object_staging: Vec<u8>,

    white_tex_bg: wgpu::BindGroup,
    deck_tex_bg: wgpu::BindGroup,
    rail_tex_bg: wgpu::BindGroup,
    signs_tex_bg: wgpu::BindGroup,
    tex_bgl: wgpu::BindGroupLayout,
    albedo_sampler: wgpu::Sampler,
    banner_sampler: wgpu::Sampler,
    banner_textures: HashMap<String, wgpu::BindGroup>,
    box_mesh: GpuMesh,
    shard_mesh: GpuMesh,
    deck_mesh: GpuMesh,
    curved_rail_mesh: GpuMesh,
    ring_tier1_mesh: GpuMesh,
    ring_tier2_mesh: GpuMesh,
    crowd_mesh: GpuMesh,
    crowd_signs_mesh: GpuMesh,
    fighter_banner_mesh: GpuMesh,
    quad_mesh: GpuMesh,
    billboard_mesh: GpuMesh,
    fighters: HashMap<String, GpuFighter>,

    offscreen: Option<OffscreenTarget>,
}

impl ArenaGpuResources {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("table_royale_scene_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("shader.wgsl").into()),
        });
        let blit_shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("table_royale_blit_shader"),
            source: wgpu::ShaderSource::Wgsl(include_str!("blit.wgsl").into()),
        });

        let shadow_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("shadow_map_depth"),
            size: wgpu::Extent3d {
                width: SHADOW_MAP_SIZE,
                height: SHADOW_MAP_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let shadow_view = shadow_tex.create_view(&Default::default());
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow_cmp_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            compare: Some(wgpu::CompareFunction::LessEqual),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });

        let shadow_camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow_camera_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: false,
                    min_binding_size: None,
                },
                count: None,
            }],
        });

        let camera_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("camera_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
            ],
        });

        let object_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("object_bgl"),
            entries: &[wgpu::BindGroupLayoutEntry {
                binding: 0,
                visibility: wgpu::ShaderStages::VERTEX_FRAGMENT,
                ty: wgpu::BindingType::Buffer {
                    ty: wgpu::BufferBindingType::Uniform,
                    has_dynamic_offset: true,
                    min_binding_size: wgpu::BufferSize::new(std::mem::size_of::<ObjectUniform>() as u64),
                },
                count: None,
            }],
        });

        let tex_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("tex_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let shadow_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow_pipeline_layout"),
            bind_group_layouts: &[Some(&shadow_camera_bgl), Some(&object_bgl)],
            immediate_size: 0,
        });

        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene_pipeline_layout"),
            bind_group_layouts: &[Some(&camera_bgl), Some(&object_bgl), Some(&tex_bgl)],
            immediate_size: 0,
        });

        let vertex_layout = wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &[
                wgpu::VertexAttribute {
                    offset: 0,
                    shader_location: 0,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 12,
                    shader_location: 1,
                    format: wgpu::VertexFormat::Float32x3,
                },
                wgpu::VertexAttribute {
                    offset: 24,
                    shader_location: 2,
                    format: wgpu::VertexFormat::Float32x2,
                },
            ],
        };

        let shadow_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("shadow_pipeline"),
            layout: Some(&shadow_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_shadow"),
                buffers: &[Some(vertex_layout.clone())],
                compilation_options: Default::default(),
            },
            fragment: None,
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview_mask: None,
            cache: None,
        });

        let scene_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("scene_pipeline"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(vertex_layout.clone())],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(true),
                depth_compare: Some(wgpu::CompareFunction::Less),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: MSAA_SAMPLES,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });

        let vfx_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("vfx_pipeline"),
            layout: Some(&scene_layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                buffers: &[Some(vertex_layout)],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: None,
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: wgpu::TextureFormat::Depth32Float,
                depth_write_enabled: Some(false),
                depth_compare: Some(wgpu::CompareFunction::LessEqual),
                stencil: Default::default(),
                bias: Default::default(),
            }),
            multisample: wgpu::MultisampleState {
                count: MSAA_SAMPLES,
                mask: !0,
                alpha_to_coverage_enabled: false,
            },
            multiview_mask: None,
            cache: None,
        });

        let blit_bgl = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("blit_bgl"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        let blit_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("blit_layout"),
            bind_group_layouts: &[Some(&blit_bgl)],
            immediate_size: 0,
        });

        let blit_pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("blit_pipeline"),
            layout: Some(&blit_layout),
            vertex: wgpu::VertexState {
                module: &blit_shader,
                entry_point: Some("vs_blit"),
                buffers: &[],
                compilation_options: Default::default(),
            },
            fragment: Some(wgpu::FragmentState {
                module: &blit_shader,
                entry_point: Some("fs_blit"),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::REPLACE),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
                compilation_options: Default::default(),
            }),
            primitive: Default::default(),
            depth_stencil: None,
            multisample: Default::default(),
            multiview_mask: None,
            cache: None,
        });

        let albedo_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("trilinear_albedo_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: if cfg!(target_arch = "wasm32") { 1 } else { 8 },
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            ..Default::default()
        });

        let blit_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("blit_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let camera_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("camera_buf"),
            size: std::mem::size_of::<CameraUniform>() as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let shadow_camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("shadow_camera_bg"),
            layout: &shadow_camera_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: camera_buf.as_entire_binding(),
            }],
        });
        let camera_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("camera_bg"),
            layout: &camera_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: camera_buf.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&shadow_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&shadow_sampler),
                },
            ],
        });

        let align = device.limits().min_uniform_buffer_offset_alignment.max(256) as usize;
        let raw_size = std::mem::size_of::<ObjectUniform>();
        let object_stride = ((raw_size + align - 1) / align) * align;

        let object_buf = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("object_buf"),
            size: (object_stride * MAX_DRAW_OBJECTS) as u64,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        let object_bg = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("object_bg"),
            layout: &object_bgl,
            entries: &[wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                    buffer: &object_buf,
                    offset: 0,
                    size: wgpu::BufferSize::new(raw_size as u64),
                }),
            }],
        });

        let white_tex_bg = upload_mipmapped_rgba_texture(
            device,
            queue,
            &tex_bgl,
            &albedo_sampler,
            1,
            1,
            &[255, 255, 255, 255],
        );
        let deck_img = image::load_from_memory(ARENA_DECK_JPG)
            .expect("decode arena deck jpg")
            .to_rgba8();
        let deck_tex_bg = upload_mipmapped_rgba_texture(
            device,
            queue,
            &tex_bgl,
            &albedo_sampler,
            deck_img.width(),
            deck_img.height(),
            deck_img.as_raw(),
        );
        let rail_img = image::load_from_memory(ARENA_RAIL_JPG)
            .expect("decode arena rail jpg")
            .to_rgba8();
        let rail_tex_bg = upload_mipmapped_rgba_texture(
            device,
            queue,
            &tex_bgl,
            &albedo_sampler,
            rail_img.width(),
            rail_img.height(),
            rail_img.as_raw(),
        );
        let banner_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("banner_clamp_sampler"),
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::MipmapFilterMode::Linear,
            anisotropy_clamp: if cfg!(target_arch = "wasm32") { 1 } else { 8 },
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            ..Default::default()
        });
        let signs_img = image::load_from_memory(CROWD_SIGNS_PNG)
            .expect("decode crowd signs png")
            .to_rgba8();
        let signs_tex_bg = upload_mipmapped_rgba_texture(
            device,
            queue,
            &tex_bgl,
            &banner_sampler,
            signs_img.width(),
            signs_img.height(),
            signs_img.as_raw(),
        );
        let mut banner_textures = HashMap::new();
        #[cfg(not(target_arch = "wasm32"))]
        for &fid in BuiltinRoster::all_ids() {
            if let Some(bytes) = fighter_banner_bytes(fid) {
                let img = image::load_from_memory(bytes)
                    .expect("decode fighter banner jpg")
                    .to_rgba8();
                let bg = upload_mipmapped_rgba_texture(
                    device,
                    queue,
                    &tex_bgl,
                    &banner_sampler,
                    img.width(),
                    img.height(),
                    img.as_raw(),
                );
                banner_textures.insert(fid.to_string(), bg);
            }
        }

        let (bv, bi) = build_unit_box_mesh();
        let box_mesh = upload_mesh(device, &bv, &bi, [1.0; 4], 0.5, 0.1, None);
        let (sv, si) = build_shard_mesh();
        let shard_mesh = upload_mesh(device, &sv, &si, [1.0; 4], 0.55, 0.12, None);
        let (dv, di) = build_cylinder_mesh(84, 1.0, 0.25);
        let deck_mesh = upload_mesh(device, &dv, &di, [1.0; 4], 0.65, 0.1, None);
        let (rv, ri) = build_curved_barrier_mesh(0.955, 1.005, 0.375, 18);
        let curved_rail_mesh = upload_mesh(device, &rv, &ri, [1.0; 4], 0.36, 0.58, None);
        let (t1v, t1i) = build_ring_annulus_mesh(6.4, 9.2, -2.6, -1.65, 72);
        let ring_tier1_mesh = upload_mesh(device, &t1v, &t1i, [0.062, 0.066, 0.078, 1.0], 0.72, 0.15, None);
        let (t2v, t2i) = build_ring_annulus_mesh(9.4, 13.5, -2.6, -0.85, 72);
        let ring_tier2_mesh = upload_mesh(device, &t2v, &t2i, [0.048, 0.052, 0.062, 1.0], 0.78, 0.10, None);
        let (cv, ci) = build_crowd_mesh();
        let crowd_mesh = upload_mesh(device, &cv, &ci, [1.0; 4], 0.78, 0.04, None);
        let (csv, csi) = build_crowd_signs_mesh();
        let crowd_signs_mesh = upload_mesh(device, &csv, &csi, [1.0; 4], 0.76, 0.02, None);
        let (fbv, fbi) = build_fighter_banner_mesh();
        let fighter_banner_mesh = upload_mesh(device, &fbv, &fbi, [1.0; 4], 0.58, 0.06, None);
        let (qv, qi) = build_flat_quad_mesh();
        let quad_mesh = upload_mesh(device, &qv, &qi, [1.0; 4], 0.5, 0.0, None);
        let (bqv, bqi) = build_billboard_quad_mesh();
        let billboard_mesh = upload_mesh(device, &bqv, &bqi, [1.0; 4], 0.8, 0.0, None);

        let mut fighters = HashMap::new();
        #[cfg(not(target_arch = "wasm32"))]
        for &fid in BuiltinRoster::all_ids() {
            let cpu = load_glb_fighter(BuiltinRoster::glb_bytes(fid));
            let textures = cpu
                .textures
                .iter()
                .map(|t| {
                    upload_mipmapped_rgba_texture(
                        device,
                        queue,
                        &tex_bgl,
                        &albedo_sampler,
                        t.width,
                        t.height,
                        &t.rgba,
                    )
                })
                .collect();
            let parts = cpu
                .parts
                .into_iter()
                .map(|(k, submeshes)| {
                    let gpu_subs = submeshes
                        .into_iter()
                        .map(|p| {
                            upload_mesh(
                                device,
                                &p.vertices,
                                &p.indices,
                                p.base_color,
                                p.roughness,
                                p.metallic,
                                p.texture_idx,
                            )
                        })
                        .collect();
                    (k, gpu_subs)
                })
                .collect();
            fighters.insert(fid.to_string(), GpuFighter { parts, textures });
        }

        Self {
            shadow_pipeline,
            scene_pipeline,
            vfx_pipeline,
            blit_pipeline,
            blit_bgl,
            target_format,
            blit_sampler,
            camera_buf,
            camera_bg,
            shadow_camera_bg,
            shadow_view,
            object_buf,
            object_bg,
            object_stride,
            object_staging: vec![0u8; object_stride * MAX_DRAW_OBJECTS],
            white_tex_bg,
            deck_tex_bg,
            rail_tex_bg,
            signs_tex_bg,
            tex_bgl,
            albedo_sampler,
            banner_sampler,
            banner_textures,
            box_mesh,
            shard_mesh,
            deck_mesh,
            curved_rail_mesh,
            ring_tier1_mesh,
            ring_tier2_mesh,
            crowd_mesh,
            crowd_signs_mesh,
            fighter_banner_mesh,
            quad_mesh,
            billboard_mesh,
            fighters,
            offscreen: None,
        }
    }

    pub fn upload_fighter_glb_if_missing(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        fid: &str,
        bytes: &[u8],
    ) {
        if self.fighters.contains_key(fid) || bytes.is_empty() {
            return;
        }
        let cpu = load_glb_fighter(bytes);
        let textures = cpu
            .textures
            .iter()
            .map(|t| {
                upload_mipmapped_rgba_texture(
                    device,
                    queue,
                    &self.tex_bgl,
                    &self.albedo_sampler,
                    t.width,
                    t.height,
                    &t.rgba,
                )
            })
            .collect();
        let parts = cpu
            .parts
            .into_iter()
            .map(|(k, submeshes)| {
                let gpu_subs = submeshes
                    .into_iter()
                    .map(|p| {
                        upload_mesh(
                            device,
                            &p.vertices,
                            &p.indices,
                            p.base_color,
                            p.roughness,
                            p.metallic,
                            p.texture_idx,
                        )
                    })
                    .collect();
                (k, gpu_subs)
            })
            .collect();
        self.fighters.insert(fid.to_string(), GpuFighter { parts, textures });
    }

    pub fn upload_fighter_banner_if_missing(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        fid: &str,
        bytes: &[u8],
    ) {
        if self.banner_textures.contains_key(fid) || bytes.is_empty() {
            return;
        }
        if let Ok(img) = image::load_from_memory(bytes) {
            let rgba = img.to_rgba8();
            let bg = upload_mipmapped_rgba_texture(
                device,
                queue,
                &self.tex_bgl,
                &self.banner_sampler,
                rgba.width(),
                rgba.height(),
                rgba.as_raw(),
            );
            self.banner_textures.insert(fid.to_string(), bg);
        }
    }

    fn ensure_offscreen(&mut self, device: &wgpu::Device, width: u32, height: u32) {
        let w = width.max(2);
        let h = height.max(2);
        if let Some(os) = &self.offscreen {
            if os.width == w && os.height == h {
                return;
            }
        }
        let extent = wgpu::Extent3d {
            width: w,
            height: h,
            depth_or_array_layers: 1,
        };
        let msaa_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_msaa_color"),
            size: extent,
            mip_level_count: 1,
            sample_count: MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let msaa_view = msaa_tex.create_view(&Default::default());

        let resolve_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_resolve_color"),
            size: extent,
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: self.target_format,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let resolve_view = resolve_tex.create_view(&Default::default());

        let depth_tex = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("offscreen_msaa_depth"),
            size: extent,
            mip_level_count: 1,
            sample_count: MSAA_SAMPLES,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::Depth32Float,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let depth_view = depth_tex.create_view(&Default::default());

        let blit_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("blit_bg"),
            layout: &self.blit_bgl,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&resolve_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&self.blit_sampler),
                },
            ],
        });

        self.offscreen = Some(OffscreenTarget {
            width: w,
            height: h,
            msaa_view,
            resolve_view,
            depth_view,
            blit_bind_group,
        });
    }
}

fn upload_mesh(
    device: &wgpu::Device,
    vertices: &[Vertex],
    indices: &[u32],
    base_color: [f32; 4],
    roughness: f32,
    metallic: f32,
    tex_bind_group_idx: Option<usize>,
) -> GpuMesh {
    let vertex_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("mesh_vb"),
        contents: bytemuck::cast_slice(vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buf = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("mesh_ib"),
        contents: bytemuck::cast_slice(indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    GpuMesh {
        vertex_buf,
        index_buf,
        index_count: indices.len() as u32,
        tex_bind_group_idx,
        base_color,
        roughness,
        metallic,
    }
}

fn downsample_rgba_2x(src: &[u8], w: u32, h: u32) -> (u32, u32, Vec<u8>) {
    let nw = (w / 2).max(1);
    let nh = (h / 2).max(1);
    let mut dst = vec![0u8; (nw * nh * 4) as usize];
    for y in 0..nh {
        for x in 0..nw {
            let sx = (x * 2).min(w - 1);
            let sy = (y * 2).min(h - 1);
            let sx1 = (sx + 1).min(w - 1);
            let sy1 = (sy + 1).min(h - 1);
            let p00 = ((sy * w + sx) * 4) as usize;
            let p10 = ((sy * w + sx1) * 4) as usize;
            let p01 = ((sy1 * w + sx) * 4) as usize;
            let p11 = ((sy1 * w + sx1) * 4) as usize;
            let out_i = ((y * nw + x) * 4) as usize;
            for c in 0..4 {
                let sum = src[p00 + c] as u32
                    + src[p10 + c] as u32
                    + src[p01 + c] as u32
                    + src[p11 + c] as u32;
                dst[out_i + c] = (sum / 4) as u8;
            }
        }
    }
    (nw, nh, dst)
}

fn upload_mipmapped_rgba_texture(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    layout: &wgpu::BindGroupLayout,
    sampler: &wgpu::Sampler,
    width: u32,
    height: u32,
    rgba: &[u8],
) -> wgpu::BindGroup {
    let max_dim = width.max(height).max(1);
    let mip_levels = (32 - max_dim.leading_zeros()).max(1);

    let tex = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("albedo_mip_tex"),
        size: wgpu::Extent3d {
            width,
            height,
            depth_or_array_layers: 1,
        },
        mip_level_count: mip_levels,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: wgpu::TextureFormat::Rgba8UnormSrgb,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });

    let mut cur_w = width;
    let mut cur_h = height;
    let mut cur_data = rgba.to_vec();

    for level in 0..mip_levels {
        queue.write_texture(
            wgpu::TexelCopyTextureInfo {
                texture: &tex,
                mip_level: level,
                origin: wgpu::Origin3d::ZERO,
                aspect: wgpu::TextureAspect::All,
            },
            &cur_data,
            wgpu::TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(4 * cur_w),
                rows_per_image: Some(cur_h),
            },
            wgpu::Extent3d {
                width: cur_w,
                height: cur_h,
                depth_or_array_layers: 1,
            },
        );
        if level + 1 < mip_levels {
            let (nw, nh, next) = downsample_rgba_2x(&cur_data, cur_w, cur_h);
            cur_w = nw;
            cur_h = nh;
            cur_data = next;
        }
    }

    let view = tex.create_view(&Default::default());
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("albedo_bg"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: wgpu::BindingResource::TextureView(&view),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::Sampler(sampler),
            },
        ],
    })
}

pub struct ArenaPaintCallback {
    pub prev_snapshot: Arc<ArenaSnapshot>,
    pub snapshot: Arc<ArenaSnapshot>,
    pub interp_alpha: f32,
    pub pending_glbs: Vec<(String, Vec<u8>)>,
    pub pending_banners: Vec<(String, Vec<u8>)>,
    pub camera: CameraOrbit,
    pub sparks: Vec<ActiveSpark>,
    pub shockwaves: Vec<ActiveShockwave>,
    pub dust: Vec<ActiveDust>,
    pub flashes: Vec<ActiveFlash>,
    pub shattered_slot: Option<usize>,
    pub crowd_excitement: f32,
    pub ko_dim: f32,
    pub viewport_px: [u32; 2],
    pub app_time: f32,
}

impl egui_wgpu::CallbackTrait for ArenaPaintCallback {
    fn prepare(
        &self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        _screen_descriptor: &egui_wgpu::ScreenDescriptor,
        egui_encoder: &mut wgpu::CommandEncoder,
        callback_resources: &mut egui_wgpu::CallbackResources,
    ) -> Vec<wgpu::CommandBuffer> {
        let Some(res) = callback_resources.get_mut::<ArenaGpuResources>() else {
            return Vec::new();
        };

        for (fid, bytes) in &self.pending_glbs {
            res.upload_fighter_glb_if_missing(device, queue, fid, bytes);
        }
        for (fid, bytes) in &self.pending_banners {
            res.upload_fighter_banner_if_missing(device, queue, fid, bytes);
        }

        let w = self.viewport_px[0].max(2);
        let h = self.viewport_px[1].max(2);
        res.ensure_offscreen(device, w, h);

        let aspect = w as f32 / h as f32;
        let target = self.camera.target + self.camera.shake_offset;
        let cam_pos = self.camera.camera_position();
        let view = Mat4::look_at_rh(cam_pos, target, Vec3::Y);
        let proj = Mat4::perspective_rh(40.0_f32.to_radians(), aspect, 0.1, 140.0);
        let view_proj = proj * view;

        let key_dir = Vec3::new(0.42, 0.90, 0.36).normalize();
        let light_pos = key_dir * 12.0;
        let light_view = Mat4::look_at_rh(light_pos, Vec3::new(0.0, 0.2, 0.0), Vec3::Y);
        let light_proj = Mat4::orthographic_rh(-5.6, 5.6, -5.6, 5.6, 1.0, 26.0);
        let light_view_proj = light_proj * light_view;

        let alpha = self.interp_alpha.clamp(0.0, 1.0);
        let prev_parts = &self.prev_snapshot.parts;

        let mut f_pos = [[0.0f32, -5.0, 0.0, 0.6]; 2];
        for slot in 0..2 {
            if self.shattered_slot == Some(slot) {
                continue;
            }
            if let Some((idx, core)) = self
                .snapshot
                .parts
                .iter()
                .enumerate()
                .find(|(_, p)| p.fighter_slot == slot && p.part_id == "core")
                .or_else(|| self.snapshot.parts.iter().enumerate().find(|(_, p)| p.fighter_slot == slot))
            {
                let cur_p = Vec3::from_array(core.pos);
                let p_interp = prev_parts
                    .get(idx)
                    .filter(|pp| pp.fighter_slot == core.fighter_slot && pp.part_id == core.part_id)
                    .map(|pp| Vec3::from_array(pp.pos).lerp(cur_p, alpha))
                    .unwrap_or(cur_p);
                let foot_r = core.half_extents[0].max(core.half_extents[2]).clamp(0.45, 0.88);
                f_pos[slot] = [p_interp.x, p_interp.y, p_interp.z, foot_r];
            }
        }

        let hazard_angle = self.prev_snapshot.hazard_angle
            + (self.snapshot.hazard_angle - self.prev_snapshot.hazard_angle) * alpha;

        let cam_u = CameraUniform {
            view_proj: view_proj.to_cols_array_2d(),
            light_view_proj: light_view_proj.to_cols_array_2d(),
            camera_pos: [cam_pos.x, cam_pos.y, cam_pos.z, 1.0],
            time_and_flags: [
                self.app_time,
                if self.snapshot.sudden_death { 1.0 } else { 0.0 },
                self.snapshot.arena_radius,
                hazard_angle,
            ],
            fighter0_pos_r: f_pos[0],
            fighter1_pos_r: f_pos[1],
            vfx_params: [self.crowd_excitement, self.ko_dim, 0.0, 0.0],
        };
        queue.write_buffer(&res.camera_buf, 0, bytemuck::bytes_of(&cam_u));

        let mut draws: Vec<DrawCommand> = Vec::with_capacity(140);
        let arena_r = self.snapshot.arena_radius;

        // 1. Studio floor
        let studio_floor = Mat4::from_translation(Vec3::new(0.0, -3.2, 0.0))
            * Mat4::from_scale(Vec3::new(22.0, 0.2, 22.0));
        draws.push(DrawCommand {
            fighter_id: None,
            part_id: None,
            submesh_idx: 0,
            mesh_kind: PrimitiveMesh::ArenaDeck,
            casts_shadow: false,
            uniform: make_obj_uniform(studio_floor, [1.0, 1.0, 1.0, 0.0], [0.85, 0.04, 3.0, 0.0]),
        });

        // 2. Pedestal & stepped amphitheater rings
        let ped_model = Mat4::from_translation(Vec3::new(0.0, -1.85, 0.0))
            * Mat4::from_scale(Vec3::new(arena_r * 0.62, 5.8, arena_r * 0.62));
        draws.push(DrawCommand {
            fighter_id: None,
            part_id: None,
            submesh_idx: 0,
            mesh_kind: PrimitiveMesh::ArenaDeck,
            casts_shadow: false,
            uniform: make_obj_uniform(ped_model, [0.095, 0.100, 0.114, 0.0], [0.55, 0.25, 5.0, 0.0]),
        });
        draws.push(DrawCommand {
            fighter_id: None,
            part_id: None,
            submesh_idx: 0,
            mesh_kind: PrimitiveMesh::RingTier1,
            casts_shadow: false,
            uniform: make_obj_uniform(Mat4::IDENTITY, [0.072, 0.078, 0.092, 0.0], [0.68, 0.18, 5.0, 0.0]),
        });
        draws.push(DrawCommand {
            fighter_id: None,
            part_id: None,
            submesh_idx: 0,
            mesh_kind: PrimitiveMesh::RingTier2,
            casts_shadow: false,
            uniform: make_obj_uniform(Mat4::IDENTITY, [0.056, 0.060, 0.074, 0.0], [0.74, 0.14, 5.0, 0.0]),
        });

        // 2c. Dense animated amphitheater crowd (418 dressed spectators in 1 draw call!)
        draws.push(DrawCommand {
            fighter_id: None,
            part_id: None,
            submesh_idx: 0,
            mesh_kind: PrimitiveMesh::Crowd,
            casts_shadow: false,
            uniform: make_obj_uniform(Mat4::IDENTITY, [1.0, 1.0, 1.0, 0.0], [0.82, 0.02, 8.0, 0.0]),
        });

        // 2d. 26 hand-held textured stadium slogan posters waving in the crowd
        draws.push(DrawCommand {
            fighter_id: None,
            part_id: None,
            submesh_idx: 0,
            mesh_kind: PrimitiveMesh::CrowdSigns,
            casts_shadow: false,
            uniform: make_obj_uniform(Mat4::IDENTITY, [1.0, 1.0, 1.0, 1.0], [0.76, 0.02, 10.0, 0.0]),
        });

        // 2e. 10 hanging active-fighter portrait stadium banners (5 Blue Corner f0 + 5 Red Corner f1)
        let banner_angles: [(f32, usize); 10] = [
            (1.92, 0),
            (2.53, 0),
            (3.14, 0),
            (3.75, 0),
            (4.36, 0),
            (-1.22, 1),
            (-0.61, 1),
            (0.0, 1),
            (0.61, 1),
            (1.22, 1),
        ];
        for &(ang, slot) in &banner_angles {
            let fid = &self.snapshot.fighter_ids[slot];
            let br = 11.4;
            let bx = ang.cos() * br;
            let bz = ang.sin() * br;
            let yaw = (-bx).atan2(-bz);
            let model = Mat4::from_translation(Vec3::new(bx, 1.45, bz))
                * Mat4::from_rotation_y(yaw)
                * Mat4::from_rotation_x(-0.16);
            let corner_tint = if slot == 0 {
                [0.24, 0.58, 0.96, 1.0]
            } else {
                [0.92, 0.32, 0.30, 1.0]
            };
            draws.push(DrawCommand {
                fighter_id: Some(fid.clone()),
                part_id: None,
                submesh_idx: 0,
                mesh_kind: PrimitiveMesh::FighterBanner,
                casts_shadow: false,
                uniform: make_obj_uniform(model, corner_tint, [0.58, 0.06, 11.0, 0.0]),
            });
        }

        // 3. Elevated combat deck
        let deck_model = Mat4::from_translation(Vec3::new(0.0, -0.25, 0.0))
            * Mat4::from_scale(Vec3::new(arena_r, 1.0, arena_r));
        draws.push(DrawCommand {
            fighter_id: None,
            part_id: None,
            submesh_idx: 0,
            mesh_kind: PrimitiveMesh::ArenaDeck,
            casts_shadow: false,
            uniform: make_obj_uniform(deck_model, [1.0, 1.0, 1.0, 0.0], [0.55, 0.12, 1.0, 0.0]),
        });

        // 4. 4 sculpted curved guard rails (cast real shadows onto deck!)
        for side in 0..4 {
            let angle = (side as f32) * std::f32::consts::FRAC_PI_2 + std::f32::consts::FRAC_PI_4;
            let rail = Mat4::from_rotation_y(-angle) * Mat4::from_scale(Vec3::new(arena_r, 1.0, arena_r));
            draws.push(DrawCommand {
                fighter_id: None,
                part_id: None,
                submesh_idx: 0,
                mesh_kind: PrimitiveMesh::CurvedRail,
                casts_shadow: true,
                uniform: make_obj_uniform(rail, [1.0, 1.0, 1.0, 0.0], [0.36, 0.58, 2.0, 0.0]),
            });
        }

        // 5. Authentic textured furniture models with sub-frame lerp/slerp interpolation (120/144/165+ FPS!)
        for (p_idx, p) in self.snapshot.parts.iter().enumerate() {
            if self.shattered_slot == Some(p.fighter_slot) && p.part_id == "core" {
                continue;
            }
            let fid = &self.snapshot.fighter_ids[p.fighter_slot];
            let cur_pos = Vec3::from_array(p.pos);
            let cur_rot = Quat::from_xyzw(p.rot[0], p.rot[1], p.rot[2], p.rot[3]).normalize();
            let (pos, rot) = if let Some(prev_p) = prev_parts
                .get(p_idx)
                .filter(|pp| pp.fighter_slot == p.fighter_slot && pp.part_id == p.part_id)
                .or_else(|| {
                    prev_parts
                        .iter()
                        .find(|pp| pp.fighter_slot == p.fighter_slot && pp.part_id == p.part_id)
                })
            {
                let pp = Vec3::from_array(prev_p.pos);
                let pr = Quat::from_xyzw(prev_p.rot[0], prev_p.rot[1], prev_p.rot[2], prev_p.rot[3])
                    .normalize();
                (pp.lerp(cur_pos, alpha), pr.slerp(cur_rot, alpha).normalize())
            } else {
                (cur_pos, cur_rot)
            };
            let model = Mat4::from_rotation_translation(rot, pos);

            if let Some(submeshes) = res.fighters.get(fid).and_then(|f| f.parts.get(&p.part_id)) {
                for (submesh_idx, m) in submeshes.iter().enumerate() {
                    if draws.len() >= MAX_DRAW_OBJECTS {
                        break;
                    }
                    let use_tex = if m.tex_bind_group_idx.is_some() { 1.0 } else { 0.0 };
                    let base = m.base_color;
                    draws.push(DrawCommand {
                        fighter_id: Some(fid.clone()),
                        part_id: Some(p.part_id.clone()),
                        submesh_idx,
                        mesh_kind: PrimitiveMesh::FighterPart,
                        casts_shadow: true,
                        uniform: make_obj_uniform(
                            model,
                            [base[0], base[1], base[2], use_tex],
                            [m.roughness, m.metallic, 0.0, if p.broken { 1.0 } else { 0.0 }],
                        ),
                    });
                }
            } else {
                let fallback = Mat4::from_scale_rotation_translation(
                    Vec3::from_array(p.half_extents),
                    rot,
                    pos,
                );
                draws.push(DrawCommand {
                    fighter_id: None,
                    part_id: None,
                    submesh_idx: 0,
                    mesh_kind: PrimitiveMesh::UnitBox,
                    casts_shadow: true,
                    uniform: make_obj_uniform(
                        fallback,
                        [0.7, 0.7, 0.72, 0.0],
                        [0.55, 0.1, 0.0, if p.broken { 1.0 } else { 0.0 }],
                    ),
                });
            }
        }

        // 6. Jagged tumbling wood/plastic/metal splinter shards & KO shatter chunks (cast real shadows!)
        for s in &self.sparks {
            if draws.len() >= MAX_DRAW_OBJECTS - 64 {
                break;
            }
            let frac = (s.life / s.max_life).clamp(0.0, 1.0);
            let shrink = (frac * 3.5).min(1.0);
            let rot = Quat::from_euler(glam::EulerRot::XYZ, s.rot.x, s.rot.y, s.rot.z);
            let model = Mat4::from_scale_rotation_translation(
                Vec3::new(s.dims[0] * shrink, s.dims[1] * shrink, s.dims[2] * shrink),
                rot,
                s.pos,
            );
            draws.push(DrawCommand {
                fighter_id: None,
                part_id: None,
                submesh_idx: 0,
                mesh_kind: PrimitiveMesh::Shard,
                casts_shadow: s.dims[0] > 0.045,
                uniform: make_obj_uniform(
                    model,
                    [s.color[0], s.color[1], s.color[2], 0.0],
                    [0.54, 0.14, 4.0, 0.0],
                ),
            });
        }

        // 7. Translucent VFX (shockwave rings + camera-facing billowing dust puffs)
        let opaque_count = draws.len().min(MAX_DRAW_OBJECTS);

        for sw in &self.shockwaves {
            if draws.len() >= MAX_DRAW_OBJECTS {
                break;
            }
            let prog = (1.0 - sw.life / sw.max_life).clamp(0.0, 1.0);
            let r = sw.max_radius;
            let model = Mat4::from_translation(Vec3::new(sw.pos.x, sw.pos.y.max(0.025), sw.pos.z))
                * Mat4::from_scale(Vec3::new(r, 1.0, r));
            draws.push(DrawCommand {
                fighter_id: None,
                part_id: None,
                submesh_idx: 0,
                mesh_kind: PrimitiveMesh::ShockwaveQuad,
                casts_shadow: false,
                uniform: make_obj_uniform(
                    model,
                    [sw.color[0], sw.color[1], sw.color[2], sw.alpha],
                    [0.2, 0.0, 6.0, prog],
                ),
            });
        }

        let cam_fwd = (target - cam_pos).normalize_or_zero();
        let cam_right = cam_fwd.cross(Vec3::Y).normalize_or_zero();
        let cam_up = cam_right.cross(cam_fwd).normalize_or_zero();
        let bb_rot = Mat4::from_cols(
            cam_right.extend(0.0),
            cam_up.extend(0.0),
            (-cam_fwd).extend(0.0),
            glam::Vec4::W,
        );

        for d in &self.dust {
            if draws.len() >= MAX_DRAW_OBJECTS {
                break;
            }
            let prog = (1.0 - d.life / d.max_life).clamp(0.0, 1.0);
            let r = d.start_radius + (d.end_radius - d.start_radius) * prog.sqrt();
            let model = Mat4::from_translation(d.pos) * bb_rot * Mat4::from_scale(Vec3::splat(r));
            draws.push(DrawCommand {
                fighter_id: None,
                part_id: None,
                submesh_idx: 0,
                mesh_kind: PrimitiveMesh::BillboardQuad,
                casts_shadow: false,
                uniform: make_obj_uniform(
                    model,
                    [d.color[0], d.color[1], d.color[2], d.alpha],
                    [d.seed[0], d.seed[1], 7.0, prog],
                ),
            });
        }

        for fl in &self.flashes {
            if draws.len() >= MAX_DRAW_OBJECTS {
                break;
            }
            let prog = (1.0 - fl.life / fl.max_life).clamp(0.0, 1.0);
            let r = fl.radius * (0.55 + 0.85 * prog.sqrt());
            let model = Mat4::from_translation(fl.pos) * bb_rot * Mat4::from_scale(Vec3::splat(r));
            draws.push(DrawCommand {
                fighter_id: None,
                part_id: None,
                submesh_idx: 0,
                mesh_kind: PrimitiveMesh::BillboardQuad,
                casts_shadow: false,
                uniform: make_obj_uniform(
                    model,
                    [fl.color[0], fl.color[1], fl.color[2], 0.95],
                    [fl.angle, 0.0, 9.0, prog],
                ),
            });
        }

        let draw_count = draws.len().min(MAX_DRAW_OBJECTS);
        for (i, d) in draws.iter().take(draw_count).enumerate() {
            let offset = i * res.object_stride;
            let bytes = bytemuck::bytes_of(&d.uniform);
            res.object_staging[offset..offset + bytes.len()].copy_from_slice(bytes);
        }
        if draw_count > 0 {
            queue.write_buffer(
                &res.object_buf,
                0,
                &res.object_staging[..draw_count * res.object_stride],
            );
        }

        // Pass 1: Real directional shadow map pass
        {
            let mut spass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("table_royale_shadow_pass"),
                color_attachments: &[],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &res.shadow_view,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(1.0),
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
                multiview_mask: None,
            });
            spass.set_pipeline(&res.shadow_pipeline);
            spass.set_bind_group(0, &res.shadow_camera_bg, &[]);
            for (i, d) in draws.iter().take(opaque_count).enumerate() {
                if !d.casts_shadow {
                    continue;
                }
                let dyn_offset = (i * res.object_stride) as u32;
                spass.set_bind_group(1, &res.object_bg, &[dyn_offset]);
                match d.mesh_kind {
                    PrimitiveMesh::CurvedRail => {
                        spass.set_vertex_buffer(0, res.curved_rail_mesh.vertex_buf.slice(..));
                        spass.set_index_buffer(res.curved_rail_mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        spass.draw_indexed(0..res.curved_rail_mesh.index_count, 0, 0..1);
                    }
                    PrimitiveMesh::Shard => {
                        spass.set_vertex_buffer(0, res.shard_mesh.vertex_buf.slice(..));
                        spass.set_index_buffer(res.shard_mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        spass.draw_indexed(0..res.shard_mesh.index_count, 0, 0..1);
                    }
                    PrimitiveMesh::UnitBox => {
                        spass.set_vertex_buffer(0, res.box_mesh.vertex_buf.slice(..));
                        spass.set_index_buffer(res.box_mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        spass.draw_indexed(0..res.box_mesh.index_count, 0, 0..1);
                    }
                    PrimitiveMesh::FighterPart => {
                        if let (Some(fid), Some(pid)) = (&d.fighter_id, &d.part_id) {
                            let mesh = &res.fighters[fid].parts[pid][d.submesh_idx];
                            spass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                            spass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                            spass.draw_indexed(0..mesh.index_count, 0, 0..1);
                        }
                    }
                    _ => {}
                }
            }
        }

        // Pass 2: Main 4x MSAA PBR + PCF Shadows + Animated Crowd + Detailed VFX pass
        let offscreen = res.offscreen.as_ref().expect("offscreen target");
        let mut rpass = egui_encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("table_royale_3d_pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: &offscreen.msaa_view,
                depth_slice: None,
                resolve_target: Some(&offscreen.resolve_view),
                ops: wgpu::Operations {
                    load: wgpu::LoadOp::Clear(wgpu::Color {
                        r: 0.036,
                        g: 0.040,
                        b: 0.052,
                        a: 1.0,
                    }),
                    store: wgpu::StoreOp::Discard,
                },
            })],
            depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                view: &offscreen.depth_view,
                depth_ops: Some(wgpu::Operations {
                    load: wgpu::LoadOp::Clear(1.0),
                    store: wgpu::StoreOp::Discard,
                }),
                stencil_ops: None,
            }),
            timestamp_writes: None,
            occlusion_query_set: None,
            multiview_mask: None,
        });

        rpass.set_pipeline(&res.scene_pipeline);
        rpass.set_bind_group(0, &res.camera_bg, &[]);

        for (i, d) in draws.iter().take(draw_count).enumerate() {
            if i == opaque_count {
                rpass.set_pipeline(&res.vfx_pipeline);
                rpass.set_bind_group(0, &res.camera_bg, &[]);
            }
            let dyn_offset = (i * res.object_stride) as u32;
            rpass.set_bind_group(1, &res.object_bg, &[dyn_offset]);

            match d.mesh_kind {
                PrimitiveMesh::ArenaDeck => {
                    let bg = if (d.uniform.extra[2] - 1.0).abs() < 0.1 {
                        &res.deck_tex_bg
                    } else {
                        &res.white_tex_bg
                    };
                    rpass.set_bind_group(2, bg, &[]);
                    rpass.set_vertex_buffer(0, res.deck_mesh.vertex_buf.slice(..));
                    rpass.set_index_buffer(res.deck_mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..res.deck_mesh.index_count, 0, 0..1);
                }
                PrimitiveMesh::UnitBox => {
                    rpass.set_bind_group(2, &res.white_tex_bg, &[]);
                    rpass.set_vertex_buffer(0, res.box_mesh.vertex_buf.slice(..));
                    rpass.set_index_buffer(res.box_mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..res.box_mesh.index_count, 0, 0..1);
                }
                PrimitiveMesh::Shard => {
                    rpass.set_bind_group(2, &res.white_tex_bg, &[]);
                    rpass.set_vertex_buffer(0, res.shard_mesh.vertex_buf.slice(..));
                    rpass.set_index_buffer(res.shard_mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..res.shard_mesh.index_count, 0, 0..1);
                }
                PrimitiveMesh::CurvedRail => {
                    rpass.set_bind_group(2, &res.rail_tex_bg, &[]);
                    rpass.set_vertex_buffer(0, res.curved_rail_mesh.vertex_buf.slice(..));
                    rpass.set_index_buffer(res.curved_rail_mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..res.curved_rail_mesh.index_count, 0, 0..1);
                }
                PrimitiveMesh::RingTier1 => {
                    rpass.set_bind_group(2, &res.white_tex_bg, &[]);
                    rpass.set_vertex_buffer(0, res.ring_tier1_mesh.vertex_buf.slice(..));
                    rpass.set_index_buffer(res.ring_tier1_mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..res.ring_tier1_mesh.index_count, 0, 0..1);
                }
                PrimitiveMesh::RingTier2 => {
                    rpass.set_bind_group(2, &res.white_tex_bg, &[]);
                    rpass.set_vertex_buffer(0, res.ring_tier2_mesh.vertex_buf.slice(..));
                    rpass.set_index_buffer(res.ring_tier2_mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..res.ring_tier2_mesh.index_count, 0, 0..1);
                }
                PrimitiveMesh::Crowd => {
                    rpass.set_bind_group(2, &res.white_tex_bg, &[]);
                    rpass.set_vertex_buffer(0, res.crowd_mesh.vertex_buf.slice(..));
                    rpass.set_index_buffer(res.crowd_mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..res.crowd_mesh.index_count, 0, 0..1);
                }
                PrimitiveMesh::CrowdSigns => {
                    rpass.set_bind_group(2, &res.signs_tex_bg, &[]);
                    rpass.set_vertex_buffer(0, res.crowd_signs_mesh.vertex_buf.slice(..));
                    rpass.set_index_buffer(res.crowd_signs_mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..res.crowd_signs_mesh.index_count, 0, 0..1);
                }
                PrimitiveMesh::FighterBanner => {
                    let tex_bg = d
                        .fighter_id
                        .as_ref()
                        .and_then(|fid| res.banner_textures.get(fid))
                        .unwrap_or(&res.white_tex_bg);
                    rpass.set_bind_group(2, tex_bg, &[]);
                    rpass.set_vertex_buffer(0, res.fighter_banner_mesh.vertex_buf.slice(..));
                    rpass.set_index_buffer(res.fighter_banner_mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..res.fighter_banner_mesh.index_count, 0, 0..1);
                }
                PrimitiveMesh::ShockwaveQuad => {
                    rpass.set_bind_group(2, &res.white_tex_bg, &[]);
                    rpass.set_vertex_buffer(0, res.quad_mesh.vertex_buf.slice(..));
                    rpass.set_index_buffer(res.quad_mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..res.quad_mesh.index_count, 0, 0..1);
                }
                PrimitiveMesh::BillboardQuad => {
                    rpass.set_bind_group(2, &res.white_tex_bg, &[]);
                    rpass.set_vertex_buffer(0, res.billboard_mesh.vertex_buf.slice(..));
                    rpass.set_index_buffer(res.billboard_mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                    rpass.draw_indexed(0..res.billboard_mesh.index_count, 0, 0..1);
                }
                PrimitiveMesh::FighterPart => {
                    if let (Some(fid), Some(pid)) = (&d.fighter_id, &d.part_id) {
                        let fighter = &res.fighters[fid];
                        let mesh = &fighter.parts[pid][d.submesh_idx];
                        let tex_bg = mesh
                            .tex_bind_group_idx
                            .and_then(|ti| fighter.textures.get(ti))
                            .unwrap_or(&res.white_tex_bg);
                        rpass.set_bind_group(2, tex_bg, &[]);
                        rpass.set_vertex_buffer(0, mesh.vertex_buf.slice(..));
                        rpass.set_index_buffer(mesh.index_buf.slice(..), wgpu::IndexFormat::Uint32);
                        rpass.draw_indexed(0..mesh.index_count, 0, 0..1);
                    }
                }
            }
        }

        Vec::new()
    }

    fn paint(
        &self,
        _info: eframe::egui::PaintCallbackInfo,
        render_pass: &mut wgpu::RenderPass<'static>,
        callback_resources: &egui_wgpu::CallbackResources,
    ) {
        let Some(res) = callback_resources.get::<ArenaGpuResources>() else {
            return;
        };
        let Some(offscreen) = &res.offscreen else {
            return;
        };
        render_pass.set_pipeline(&res.blit_pipeline);
        render_pass.set_bind_group(0, &offscreen.blit_bind_group, &[]);
        render_pass.draw(0..3, 0..1);
    }
}

fn make_obj_uniform(model: Mat4, tint: [f32; 4], extra: [f32; 4]) -> ObjectUniform {
    let normal_mat = model.inverse().transpose();
    ObjectUniform {
        model: model.to_cols_array_2d(),
        normal_mat: normal_mat.to_cols_array_2d(),
        tint,
        extra,
    }
}
